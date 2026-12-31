import os
import sys
import gzip
import json
import numpy as np
from glob import glob
import argparse
from curobo.util_file import (
    get_manip_configs_path,
    get_output_path,
    get_assets_path,
    join_path,
    load_yaml,
    write_yaml,
)
import subprocess
import multiprocessing
import datetime
import signal
import time
from collections import defaultdict

# Scene key weight is exp(-min(SCENE_N_CAP, N)), N = succ_traj count of the scene cfg
# under that template. cfg
# under that template.
SCENE_N_CAP = 10


def _scene_key(rel_dir):
    """<template>/<object>/<scene type>/<scene name>: each template counts its own
    succ_traj on a scene cfg. Keep equal to dexonomy/util/traj_stats.py stat_key."""
    return os.path.normpath(rel_dir)


def _count_succ_traj(succ_traj_dir):
    count = defaultdict(int)
    if not succ_traj_dir or not os.path.isdir(succ_traj_dir):
        return count
    for dirpath, _, filenames in os.walk(succ_traj_dir):
        n = sum(f.endswith(".npy") for f in filenames)
        if n:
            count[_scene_key(os.path.relpath(dirpath, succ_traj_dir))] += n
    return count


def _load_stats(stats_dir, grasp_root):
    """Newest readable snapshot written by dexonomy/util/traj_stats.py for grasp_root, or None."""
    if not stats_dir or not os.path.isdir(stats_dir):
        return None
    for path in sorted(glob(os.path.join(stats_dir, "stats_*.json.gz")), reverse=True):
        try:
            with gzip.open(path, "rt") as f:
                snap = json.load(f)
        except (OSError, EOFError, ValueError):
            continue
        if os.path.realpath(snap["grasp_dir"]) != os.path.realpath(grasp_root):
            print(f"ignore {path}: it scanned {snap['grasp_dir']}, not {grasp_root}")
            return None
        print(
            f"use {path} (scan started {datetime.datetime.fromtimestamp(snap['scan_start'])}): "
            f"{snap['n_grasp']} grasps, {snap['n_succ_traj']} succ_traj, keyed by "
            f"{snap.get('stat_key', 'object/scene_type/scene_name (templates merged)')}"
        )
        return snap
    return None


def _sample_grasps(scene_grasps, succ_count, n_sample, tag, per_key_cap=True, equal_weight=False):
    """Draw n_sample (grasp path, sample tag) pairs: keys with weight
    exp(-min(SCENE_N_CAP, N)), then grasps of each picked key uniformly.

    per_key_cap: weighted draw without replacement, each key at most once, or at most
    n_sample // n_new + 1 times when n_sample > n_new, n_new = number of keys with weight
    1 (no succ_traj yet; all keys if there are none). Otherwise keys are drawn with
    replacement.

    equal_weight: every key has weight 1 whatever its succ_traj count, so with n_sample = number of
    keys each key is drawn exactly once per pass."""
    if len(scene_grasps) == 0 or n_sample <= 0:
        return []
    scenes = sorted(scene_grasps)
    n_succ = np.array([succ_count.get(s, 0) for s in scenes])
    weight = np.exp(-np.minimum(SCENE_N_CAP, n_succ).astype(np.float64))
    if equal_weight:
        n_succ = np.zeros_like(n_succ)
        weight = np.ones(len(scenes))
    rng = np.random.default_rng()
    if per_key_cap:
        n_new = int((n_succ == 0).sum()) or len(scenes)
        cap = 1 if n_sample <= n_new else n_sample // n_new + 1
        slot = np.repeat(np.arange(len(scenes)), cap)
        # Efraimidis-Spirakis: the n_sample smallest Exp(1)/w are a weighted draw without replacement
        score = rng.exponential(size=len(slot)) / weight[slot]
        picked = slot[np.argpartition(score, n_sample - 1)[:n_sample]]
    else:
        cap = None
        picked = rng.choice(len(scenes), size=n_sample, p=weight / weight.sum())
    keys, counts = np.unique(picked, return_counts=True)
    print(
        f"{len(scenes)} scene keys with grasps, {int((n_succ > 0).sum())} with succ_traj; "
        f"draw {n_sample} grasps from {len(keys)} scene keys "
        f"(per-key cap {cap}, max drawn {counts.max()})"
    )
    paths = []
    for i, m in zip(keys, counts):
        files = scene_grasps[scenes[i]]
        paths.extend(files[j] for j in rng.choice(len(files), size=m, replace=m > len(files)))
    rng.shuffle(paths)
    return [(p, f"{tag}_{k}") for k, p in enumerate(paths)]


# A Warp/CUDA "illegal memory access" (error 700) is sticky: the worker process keeps running but every
# later CUDA call fails, so it produces nothing. Watch the worker log, kill the whole process group on
# that error and start the worker again; grasps that already have results are skipped on restart.
_CUDA_FATAL = b"illegal memory access"
_FAST_FAIL_S = 120
_MAX_FAST_FAILS = 20
_MAX_RESTARTS = 50  # a worker that keeps crashing (same grasp every time) gives up so the pass can end; the next pass resamples


def _log_line(output_path, msg):
    with open(output_path, "a") as f:
        f.write(f"[watchdog][{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def _run_with_restart(cmd, output_path, poll=10):
    restarts = fast_fails = 0
    while True:
        started = time.time()
        with open(output_path, "a") as out:
            proc = subprocess.Popen(cmd, shell=True, stdout=out, stderr=out, start_new_session=True)
        pos = os.path.getsize(output_path)
        fatal = False
        while proc.poll() is None:
            time.sleep(poll)
            size = os.path.getsize(output_path)
            if size > pos:
                with open(output_path, "rb") as f:
                    f.seek(max(pos, size - (4 << 20)))
                    fatal = _CUDA_FATAL in f.read()
                pos = size
            if fatal:
                _log_line(output_path, "CUDA illegal memory access, killing worker")
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
        rc = proc.wait()
        if rc == 0 and not fatal:
            return
        restarts += 1
        fast_fails = fast_fails + 1 if time.time() - started < _FAST_FAIL_S else 0
        if restarts > _MAX_RESTARTS or fast_fails >= _MAX_FAST_FAILS:
            _log_line(output_path, f"give up after {restarts} restarts (rc={rc}, fast fails {fast_fails})")
            return
        _log_line(output_path, f"restart {restarts} (rc={rc}, fatal={fatal})")
        time.sleep(5)


def worker(
    gpu_id,
    task,
    manip_path,
    save_folder,
    output_path,
    save_mode,
    parallel_world,
    skip,
    randomize_g3_base,
    approach_to_grasp,
    ignore_near_grasp_collision,
    extra="",
):
    if True:
        python = sys.executable
        if task == "grasp":
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} {python} example_grasp/plan_batch_env.py -c {manip_path} -f {save_folder} -m {save_mode} -w {parallel_world}"
        elif task == "mogen_dexonomy":
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} {python} example_grasp/plan_mogen_dexonomy.py -c {manip_path} -f {save_folder} -m {save_mode}"
            if not randomize_g3_base:
                cmd += " --no-randomize-g3-base"
            cmd += " --approach-to-grasp" if approach_to_grasp else " --no-approach-to-grasp"
            cmd += (
                " --ignore-near-grasp-collision"
                if ignore_near_grasp_collision
                else " --no-ignore-near-grasp-collision"
            )
            cmd += extra
        else:
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} {python} example_grasp/plan_mogen_batch.py -c {manip_path} -f {save_folder} -m {save_mode} -t {task}"
        if not skip:
            cmd += " -k"
        _run_with_restart(cmd, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-c",
        "--manip_cfg_file",
        type=str,
        default="fc_leap.yml",
        help="config file path",
    )

    parser.add_argument(
        "-i",
        "--template_path",
        type=str,
        default=None,
        help="Input template path.",
    )

    parser.add_argument(
        "-e",
        "--exp_name",
        type=str,
        default=None,
        help="folder to save. Overwrite the one in manip config.",
    )

    parser.add_argument(
        "-t",
        "--task",
        choices=["grasp", "mogen", "grasp_and_mogen", "mogen_dexonomy"],
        default="grasp",
    )

    parser.add_argument(
        "-m",
        "--save_mode",
        choices=["usd", "npy", "usd+npy", "none"],
        default="npy",
    )

    parser.add_argument(
        "-w",
        "--parallel_world",
        type=int,
        default=20,
        help="parallel world num (only used when task=grasp)",
    )

    parser.add_argument(
        "-k",
        "--skip",
        action="store_false",
        help="If True, skip existing files. (default: True)",
    )

    parser.add_argument("-g", "--gpu", nargs="+", required=True, help="gpu id list")
    parser.add_argument(
        "--succ_traj_dir",
        type=str,
        default=None,
        help="mogen_dexonomy: succ_traj folder whose per-scene counts weight the scene sampling.",
    )
    parser.add_argument(
        "--equal_weight",
        action="store_true",
        help="mogen_dexonomy: ignore succ_traj counts, every scene key has the same sampling weight.",
    )
    parser.add_argument(
        "--n_sample",
        type=int,
        default=None,
        help="mogen_dexonomy: grasps drawn in this pass. Default: number of input grasp files.",
    )
    parser.add_argument(
        "--stats_dir",
        type=str,
        default=None,
        help=(
            "mogen_dexonomy: folder of progress snapshots (dexonomy/util/traj_stats.py). "
            "If it holds one, take the grasp files and succ_traj counts from the newest "
            "instead of walking the grasp and succ_traj folders."
        ),
    )
    parser.add_argument(
        "--persistent_index",
        type=str,
        default=None,
        help=(
            "mogen_dexonomy: persistent workers. Skip the folder scan and the fixed grasp list; every worker keeps its models "
            "loaded and draws batches from this index (dexonomy/script/traj_prefilter.py) until BODEX_PERSIST_STOP exists."
        ),
    )
    parser.add_argument("--persistent_batch", type=int, default=48, help="persistent: grasps per drawn batch")
    parser.add_argument(
        "--procs_per_gpu", type=int, default=1, help="persistent: planner processes per GPU (default 1)"
    )
    parser.add_argument(
        "--no_type_weight",
        action="store_true",
        help="persistent: draw scene types uniformly instead of with probability proportional to exp(-10 p)",
    )
    parser.add_argument(
        "--randomize-g3-base",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_RANDOMIZE_G3_BASE", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "Before aligning the object, move the G3 chassis by at most 10 cm "
            "in XY (at most 5 cm forward) around its nominal offset and yaw it by a truncated normal "
            "(right arm: 10 deg in [-5, 25]; left arm: -10 deg in [-25, 5]). "
            "Default: enabled. Disable with --no-randomize-g3-base."
        ),
    )
    parser.add_argument(
        "--approach-to-grasp",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_APPROACH_TO_GRASP", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "mogen_dexonomy: plan the approach to the grasp pose instead of "
            "the pregrasp waypoints. Default: enabled."
        ),
    )
    parser.add_argument(
        "--ignore-near-grasp-collision",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("BODEX_IGNORE_NEAR_GRASP_COLLISION", "1").lower()
        not in ("0", "false", "no"),
        help=(
            "mogen_dexonomy: zero scene-collision weight on the grasp frame "
            "and the neighboring frame. Default: enabled."
        ),
    )
    args = parser.parse_args()

    manip_config_data = load_yaml(join_path(get_manip_configs_path(), args.manip_cfg_file))
    if args.template_path is not None:
        manip_config_data["world"]["template_path"] = args.template_path

    template_path = join_path(get_assets_path(), manip_config_data["world"]["template_path"])
    grasp_root = os.path.dirname(template_path.split("**")[0].rstrip(os.sep) + os.sep)
    grasp_path_lst = None
    scene_grasps = succ_count = None
    persistent = args.task == "mogen_dexonomy" and args.persistent_index is not None
    if persistent:
        # No scan, no sampled list: every worker loads the index and draws its own batches.
        stats = None
        all_obj_num = 0
        original_start = 0
    elif (
        manip_config_data["world"]["start"] is not None
        and manip_config_data["world"]["end"] is not None
    ):
        all_obj_num = manip_config_data["world"]["end"] - manip_config_data["world"]["start"]
        original_start = manip_config_data["world"]["start"]
    else:
        stats = _load_stats(args.stats_dir, grasp_root) if args.task == "mogen_dexonomy" else None
        if stats is not None:
            scene_grasps = {
                k: [os.path.join(grasp_root, p) for p in v] for k, v in stats["grasp_files"].items()
            }
            succ_count = stats["succ_traj_count"]
            grasp_path_lst = [p for v in scene_grasps.values() for p in v]
        else:
            grasp_path_lst = sorted(glob(template_path, recursive=True))
        all_obj_num = len(grasp_path_lst)
        original_start = 0
    obj_num_lst = np.array([all_obj_num // len(args.gpu)] * len(args.gpu))
    obj_num_lst[: (all_obj_num % len(args.gpu))] += 1
    assert obj_num_lst.sum() == all_obj_num

    p_list = []
    if args.exp_name is not None:
        manip_config_data["exp_name"] = args.exp_name
    if manip_config_data["exp_name"] is not None:
        if not os.path.abspath(manip_config_data["exp_name"]):
            save_folder = os.path.join(
                args.manip_cfg_file[:-4], manip_config_data["exp_name"], "grasp_data"
            )
        else:
            save_folder = manip_config_data["exp_name"]
    else:
        save_folder = os.path.join(
            args.manip_cfg_file[:-4],
            datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S"),
            "grasp_data",
        )

    runinfo_folder = os.path.join(
        get_output_path(), os.path.dirname(save_folder), "log/bodex_mogen"
    )
    os.makedirs(runinfo_folder, exist_ok=True)

    # Each worker would otherwise glob the grasp folder again, which takes hours
    # on the shared filesystem. Only DexonomyConfigDataset reads a .txt list.
    if args.task == "mogen_dexonomy" and grasp_path_lst is not None:
        if scene_grasps is None:
            scene_grasps = defaultdict(list)
            for p in grasp_path_lst:
                scene_grasps[_scene_key(os.path.dirname(os.path.relpath(p, grasp_root)))].append(p)
            succ_count = _count_succ_traj(args.succ_traj_dir)
        per_key_cap = stats is None or "stat_key" in stats
        if args.n_sample is not None:
            n_sample = args.n_sample
        else:
            n_sample = len(scene_grasps) if per_key_cap else len(grasp_path_lst)
        sample_lst = _sample_grasps(
            scene_grasps,
            succ_count,
            n_sample,
            "s" + datetime.datetime.now().strftime("%Y%m%d%H%M%S"),
            # snapshots without "stat_key" come from a scanner started before the
            # per-template keys; keep that run's with-replacement draw
            per_key_cap=per_key_cap,
            equal_weight=args.equal_weight,
        )
        grasp_list_path = join_path(runinfo_folder, "grasp_list.txt")
        with open(grasp_list_path + ".tmp", "w") as f:
            f.writelines(f"{p}\t{tag}\n" for p, tag in sample_lst)
        os.replace(grasp_list_path + ".tmp", grasp_list_path)
        manip_config_data["world"]["template_path"] = grasp_list_path
        all_obj_num = len(sample_lst)
        obj_num_lst = np.array([all_obj_num // len(args.gpu)] * len(args.gpu))
        obj_num_lst[: (all_obj_num % len(args.gpu))] += 1
        print(f"write {len(sample_lst)} sampled grasps to {grasp_list_path}")

    # create tmp manip cfg files
    worker_gpus = list(args.gpu)
    if persistent:
        # The dataset starts empty: the workers replace its list with drawn batches.
        placeholder = join_path(runinfo_folder, "persistent_placeholder.txt")
        open(placeholder, "w").close()
        manip_config_data["world"]["template_path"] = placeholder
        worker_gpus = [g for _ in range(max(1, args.procs_per_gpu)) for g in args.gpu]
        # Stale heartbeats from a previous run would hide a dead worker from the supervisor.
        for old in glob(join_path(runinfo_folder, "hb_*")):
            os.remove(old)
        print(f"persistent: {len(worker_gpus)} workers on gpus {args.gpu} x {max(1, args.procs_per_gpu)}")
    for i, gpu_id in enumerate(worker_gpus):
        new_manip_path = join_path(runinfo_folder, str(i) + "_config.yml")
        if persistent:
            manip_config_data["world"]["start"] = 0
            manip_config_data["world"]["end"] = 1
        else:
            manip_config_data["world"]["start"] = int(original_start + (obj_num_lst[:i]).sum())
            manip_config_data["world"]["end"] = int(original_start + (obj_num_lst[: (i + 1)]).sum())
        write_yaml(manip_config_data, new_manip_path)

        output_path = join_path(runinfo_folder, str(i) + "_output.txt")
        extra = ""
        if persistent:
            extra = (
                f" --persistent_index {args.persistent_index} --persistent_batch {args.persistent_batch}"
                f" --worker_id {i} --succ_traj_dir {args.succ_traj_dir}"
                f" --heartbeat {join_path(runinfo_folder, f'hb_{i}')}"
            )
            if args.no_type_weight:
                extra += " --no_type_weight"

        p = multiprocessing.Process(
            target=worker,
            args=(
                gpu_id,
                args.task,
                new_manip_path,
                save_folder,
                output_path,
                args.save_mode,
                args.parallel_world,
                args.skip,
                args.randomize_g3_base,
                args.approach_to_grasp,
                args.ignore_near_grasp_collision,
                extra,
            ),
        )
        p.start()
        print(f"create process :{p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
