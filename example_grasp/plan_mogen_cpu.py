"""CPU G3 Sharpa approach planning for trusted Dexonomy succ_grasp files."""

from __future__ import annotations

import g3_cli  # noqa: E402  (mode flags -> environment, before g3_side/cpu_g3 read it at import)

g3_cli.apply_early()

import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import time
import zlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import dexonomy.sim
import numpy as np
import torch
import yaml
from cpu_g3 import FPS, Failure, Scene
from cpu_paths import PLANNERS, seed_ompl
from g3_fingers import grasp_collision_enabled
from g3_posture import G3PostureSampler
from g3_side import HAND_CFG, MANIP, SIDE
from omegaconf import OmegaConf
from traj_detour import detour_metrics

DEX = Path(dexonomy.sim.__file__).resolve().parents[2]
CONTENT = Path(__file__).resolve().parents[1] / "src/curobo/content"




def configure_tables():
    # world_cfg_generator reads table locations at import time.
    os.environ["BODEX_FINITE_TABLE"] = "g3"
    for key, name in [
        ("ASSET_DIR", "table_3dgs"),
        ("MESH_DIR", "table_mesh"),
        ("SCALE_FILE", "table_scales.json"),
    ]:
        os.environ.setdefault("BODEX_G3_TABLE_" + key, str(DEX / "assets/object" / name))


def config():
    cfg = OmegaConf.load(DEX / "dexonomy/config/base.yaml")
    cfg.asset_root = str(DEX / "assets")
    cfg.hand = OmegaConf.load(DEX / "dexonomy/config/hand" / HAND_CFG)
    cfg.op = OmegaConf.load(DEX / "dexonomy/config/op/eval.yaml")
    cfg.skip_traj = False
    cfg.tmpl_upd_mode = "disabled"
    # Dexonomy's push gate (traj_require_clean) keeps its config default; bodex-ump runs set it off with --eval-override traj_require_clean=false
    # Space separated hydra style overrides, e.g. "traj_scene_mode=clutter traj_closed_loop=true" (set by g3_cli --scene-mode/--eval-override).
    extra = os.environ.get("G3_EVAL_OVERRIDES", "").split()
    if extra:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(extra))
    return cfg


def evaluate(path, out):
    # _single_eval annotates failed inputs. Only call it on our local outputs.
    from dexonomy.op.eval_data import _single_eval

    cfg = config()
    cfg.traj_dir = str(out / "traj_data")
    cfg.succ_traj_dir = str(out / "succ_traj")
    cfg.debug_dir = str(out / "debug")
    success = out / "succ_traj" / path.relative_to(out / "traj_data")
    _single_eval.__wrapped__((str(path), cfg))
    return success.is_file()


def replay(path, reference):
    """Transfer raw floating-hand targets using ONLY the saved scene transform."""
    from curobo.util import world_cfg_generator as world

    record = np.load(path, allow_pickle=True).item()
    if str(record["scene_path"]) != str(reference["scene_path"]):
        raise ValueError("Reference scene does not match grasp")
    scene = world.load_scene_cfg(str(record["scene_path"]))
    pose = scene["scene"][scene["task"]["obj_name"]]["pose"]
    dst = reference["g3_obj_pose"].reshape(7)
    rot = world.numpy_quaternion_to_matrix(dst[3:]) @ world.numpy_quaternion_to_matrix(pose[3:]).T
    for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
        values = world._rotate_poses(record[key], pose[:3], rot)
        values[:, :3] += dst[:3] - pose[:3]
        record[key] = values
    for key in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
        if not np.allclose(record[key], reference[key], atol=1e-6):
            raise ValueError(f"Reference {key} does not match transformed succ_grasp")
    record.update({k: v for k, v in reference.items() if k.startswith("g3_")})
    return record


def prepare(source, reference, seed, start, hand_cfg, names, urdf, draws, target, *, solve_ik=True):
    from curobo.util import world_cfg_generator as world

    rng = np.random.default_rng(seed)
    if reference is not None:
        record = replay(source, reference)
        scene = Scene(record, hand_cfg, names)
        if not scene.start_clear(start):
            raise Failure("start_clearance")
        return record, scene, 0, scene.endpoints(start, rng, target)
    sampler = G3PostureSampler(urdf, f"{SIDE}_arm_base_link", world.G3_SHOULDER_POS[SIDE], seed)
    dataset = world.DexonomyConfigDataset("dexonomy", str(source), None, None)
    for draw in range(draws):
        posture = sampler.next()
        dataset.g3_shoulder_pos = sampler.shoulder
        record = dataset.load(0, resample=draw)
        if record.get("missing"):
            raise FileNotFoundError(source)
        if record.get("clutter_unplaceable"):
            cause = "clutter_unplaceable"
            continue
        record["g3_posture"] = posture
        if (
            np.linalg.norm(record[target + "_qpos_urdf"][0, :3] - sampler.shoulder)
            > world.G3_MAX_REACH
        ):
            cause = "reach"
            continue
        scene = Scene(record, hand_cfg, names)
        if not scene.start_clear(start):
            cause = "start_clearance"
            continue
        if not solve_ik:
            return record, scene, draw, None
        try:
            endpoints = scene.endpoints(start, rng, target)
        except Failure as exc:
            if str(exc) not in ("grasp_ik", "pregrasp_ik", "grasp_self"):
                raise
            cause = str(exc)
            continue
        return record, scene, draw, endpoints
    raise Failure(cause)


def metrics(scene, traj, target):
    desired = scene.goal if target == "grasp" else scene.pre
    pos, quat = scene.batch_fk(torch.from_numpy(traj))
    pos, quat = pos.numpy(), quat.numpy()
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) * FPS
    angle = 2 * np.arccos(np.clip(abs(np.sum(quat[1:] * quat[:-1], axis=1)), 0, 1))
    diff = desired[:3] - pos[-1]
    rot = 2 * np.arccos(np.clip(abs(desired[3:7] @ quat[-1]), 0, 1))
    stats = dict(
        frames=len(traj),
        error_mm=np.linalg.norm(diff) * 1000,
        error_deg=np.rad2deg(rot),
        max_mps=speed.max(),
        max_dps=np.rad2deg(angle.max()) * FPS,
        **detour_metrics(traj),
    )
    return stats


def trajectory_record(record, raw, traj, pre_index, names, planner, target, close_info=None):
    data = {
        k: np.asarray(v).reshape(1, -1)
        for k, v in record.items()
        if (k.startswith("g3_") and k != "g3_table_asset") or k in ("n_evo", "target_index", "target_oid", "target_asset_id")
    }
    for k in ("pregrasp_qpos", "grasp_qpos", "squeeze_qpos"):
        data[k] = record[k]
    data.update(
        robot_pose=traj,
        robot_pose_raw=raw,
        joint_names=names,
        scene_path=str(record["scene_path"]),
        g3_table_asset=str(record["g3_table_asset"]),
        approach_target=target,
        approach_fps=np.array([float(FPS)]),
        finger_close_steps=np.array([len(traj) - 1]),
        finger_close_profile="via_pregrasp",
        pregrasp_index=pre_index,
        planner=planner,
    )
    for key, value in (close_info or {}).items():
        if value is not None:
            data[key] = np.array([value]) if key.endswith(("_steps", "_knots")) else value
    return data


def save_record(path, record, raw, traj, pre_index, names, planner, target, close_info=None):
    data = trajectory_record(record, raw, traj, pre_index, names, planner, target, close_info)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, data)


def arm_setup():
    manip = yaml.safe_load((CONTENT / "configs/manip" / MANIP).read_text())
    robot = yaml.safe_load((CONTENT / "configs/robot" / manip["robot_file_with_arm"]).read_text())
    kin = robot["robot_cfg"]["kinematics"]
    names = [name for group in kin["grad_group_names"] for name in group]
    start = np.array(manip["mogen_init"])
    return start, names, CONTENT / "assets" / kin["urdf_path"]


def process(job):
    source, ref_path, args = job
    seed = zlib.crc32(str(source).encode(), args.seed)
    seed_ompl(seed)
    result = {"source": str(source), "seed": seed, "target": args.target, "planners": {}}
    t0 = time.perf_counter()
    cfg = config()
    start, names, urdf = arm_setup()
    rel = relative_name(source)
    ref = None
    if ref_path:
        result["reference"] = str(ref_path)
        ref = np.load(ref_path, allow_pickle=True).item()
        if ref["joint_names"] != names or not np.allclose(ref["robot_pose"][0], start, atol=1e-4):
            raise ValueError("Reference joint order or start differs")
        if args.evaluate:
            copy = args.output / "traj_data" / "curobo" / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ref_path, copy)
            result["curobo_lift"] = evaluate(copy, args.output)
            t0 = time.perf_counter()
    try:
        record, scene, draw, (pre, close) = prepare(
            source,
            ref,
            seed,
            start,
            cfg.hand.arm_hand,
            names,
            urdf,
            args.draws,
            args.target,
        )
        result["draw"] = draw
    except Failure as e:
        result["failure"] = str(e)
        return result
    result["setup_s"] = time.perf_counter() - t0
    paths = {}
    for name in args.planners:
        t0 = time.perf_counter()
        try:
            raw, traj, index = scene.plan(name, start, pre, close, args.attempts)
        except Failure as e:
            result["planners"][name] = {"failure": str(e), "seconds": time.perf_counter() - t0}
            continue
        stats = dict(seconds=time.perf_counter() - t0, **metrics(scene, traj, args.target))
        path = args.output / "traj_data" / name / rel
        save_record(path, record, raw, traj, index, names, name, args.target, scene.close_info)
        if scene.close_info:
            stats["closure"] = scene.close_info
        paths[name] = traj
        stats["file"] = str(path)
        if args.evaluate:
            stats["lift"] = evaluate(path, args.output)
        result["planners"][name] = stats
    if ref is not None and ref["approach_target"] == args.target:
        paths["curobo"] = ref["robot_pose"]
        result["curobo"] = metrics(scene, paths["curobo"], args.target)
    result["separation_mm"] = separation(paths)
    return result


def separation(paths):
    """Mean wrist separation at equal fractions of wrist arc length, ignoring speed."""
    from traj_detour import _fk_wrist, _origins

    sampled, diff = {}, {}
    for name, q in paths.items():
        xyz = _fk_wrist(q[:, :7], _origins(SIDE))
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        x = np.linspace(0, arc[-1], 101)
        points = np.stack([np.interp(x, arc, col) for col in xyz.T], axis=1)
        for other, prev in sampled.items():
            diff[other + "/" + name] = np.linalg.norm(points - prev, axis=1).mean() * 1000
        sampled[name] = points
    return diff


def run(job):
    try:
        return process(job)
    except Exception as exc:  # noqa: BLE001 - isolate bad inputs but fail the batch on exit
        import traceback

        traceback.print_exc()
        return {"source": str(job[0]), "error": repr(exc)}


def relative_name(source):
    root = next((p for p in source.parents if p.name in ("succ_grasp", "traj_data", "succ_traj")), source.parent)
    return source.relative_to(root)


def inputs(path, limit, seed):
    if path.is_dir():
        # One random grasp per object, without walking millions of files.
        rng = random.Random(seed)
        objects = sorted(path.glob("*/*"))
        rng.shuffle(objects)
        lines = []
        for obj in objects:
            scenes = sorted(obj.glob("*/*"))
            rng.shuffle(scenes)
            for scene in scenes:
                files = sorted(scene.glob("*_grasp.npy"))
                if files:
                    lines.append(str(rng.choice(files)))
                    break
            if len(lines) == limit:
                break
        return lines
    if path.suffix == ".npy":
        return [str(path)]
    return [s.strip() for s in path.read_text().splitlines() if s.strip()][:limit]


def summarize(rows, names):
    out = {
        "inputs": len(rows),
        "errors": sum("error" in r for r in rows),
        "failures": Counter(r["failure"] for r in rows if "failure" in r),
    }
    out["any_cpu_lift"] = (
        sum(any(p.get("lift") for p in r.get("planners", {}).values()) for r in rows)
        if any("lift" in p for r in rows for p in r.get("planners", {}).values())
        else None
    )
    for name in names:
        runs = [r["planners"][name] for r in rows if name in r.get("planners", {})]
        out[name] = {
            "planned": sum("file" in p for p in runs),
            "lift": sum(p.get("lift", False) for p in runs)
            if any("lift" in p for p in runs)
            else None,
            "failures": Counter(p["failure"] for p in runs if "failure" in p),
        }
    if any("curobo_lift" in r for r in rows):
        out["curobo_lift"] = sum(r.get("curobo_lift", False) for r in rows)
        out["additional_cpu_lift"] = sum(
            r.get("curobo_lift") is False and any(p.get("lift") for p in r["planners"].values())
            for r in rows
        )
    # Compare only like targets. Equal arc fractions avoid counting speed
    # differences as new geometry, even if one trajectory has more frames.
    pairs = sorted({k for r in rows for k in r.get("separation_mm", {})})
    for key in pairs:

        def lifted(row, name):
            if name == "curobo":
                return row.get("curobo_lift")
            return row["planners"][name].get("lift")

        values = [
            r["separation_mm"][key]
            for r in rows
            if key in r.get("separation_mm", {}) and all(lifted(r, name) for name in key.split("/"))
        ]
        if values:
            out.setdefault("lifted_pairs", {})[key] = {
                "count": len(values),
                "median_wrist_separation_mm": float(np.median(values)),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g3_cli.add_arguments(parser)
    parser.add_argument(
        "input", type=Path, help="succ_grasp directory, single npy, or text manifest"
    )
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--planners", nargs="+", choices=list(PLANNERS), default=list(PLANNERS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--target", choices=["grasp", "pregrasp"], default="grasp")
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    args.open_hand_grasp = args.target == "grasp" and grasp_collision_enabled()
    if min(args.workers, args.draws, args.attempts) < 1:
        parser.error("workers, draws and attempts must be positive")
    configure_tables()
    torch.set_num_threads(1)
    if len(set(args.planners)) != len(args.planners):
        parser.error("Specify each planner once")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    lines = inputs(args.input, args.limit, args.seed)
    jobs = []
    for line in lines:
        source, _, ref = line.partition("\t")
        jobs.append((Path(os.path.abspath(source)), Path(ref) if ref else None, args))
    if not jobs or len({relative_name(j[0]) for j in jobs}) != len(jobs):
        parser.error("Provide a nonempty list of distinct succ_grasp paths")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "inputs.txt").write_text("".join(s + "\n" for s in lines))
    versions = {name: version(name) for name in ("mink", "daqp", "ompl", "mujoco", "qpsolvers")}
    (args.output / "options.json").write_text(
        json.dumps({**vars(args), "versions": versions}, default=str, indent=2)
    )
    # Import after configure_tables and before Linux workers fork. Start a
    # fresh process per case so OMPL's global RNG can be seeded per source.
    import curobo.util.world_cfg_generator  # noqa: F401

    rows = []
    with (
        (args.output / "results.jsonl").open("w") as fp,
        mp.Pool(args.workers, maxtasksperchild=1) as pool,
    ):
        for result in pool.imap(run, jobs):
            print(json.dumps(result), file=fp, flush=True)
            rows.append(result)
            print(
                result.get("error")
                or result.get("failure")
                or {
                    k: v.get("failure", v.get("lift", "planned"))
                    for k, v in result["planners"].items()
                },
                flush=True,
            )
    summary = summarize(rows, args.planners)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    errors = summary["errors"]
    if errors:
        raise SystemExit(f"{errors} input or runtime errors, see results.jsonl")


if __name__ == "__main__":
    main()
