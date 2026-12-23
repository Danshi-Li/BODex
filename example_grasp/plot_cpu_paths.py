"""Compare saved G3 plans and MuJoCo rollouts without running a planner."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco as mj
import numpy as np
from dexonomy.sim.mujoco_env import apply_g3_posture
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from motion_policy import path_lengths
from plan_mogen_cpu import config, relative_name
from scipy.spatial.transform import Rotation

METHODS = {
    "curobo": ("cuRobo", "#1659ad", "-"),
    "mink": ("Mink", "#d35418", (0, (5, 2))),
    "ompl_rrt_connect": ("RRTConnect", "#008075", (0, (7, 2, 1.5, 2))),
    "ompl_prm": ("PRM", "#8a42af", (0, (1.3, 1.6))),
}


def comparisons(run):
    """Use local evaluation copies. A cuRobo grasp cannot match a pregrasp."""
    for line in (run / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        names = {k: v.get("lift") for k, v in row["planners"].items() if "file" in v}
        if "curobo_lift" in row and "curobo" in row:
            names["curobo"] = row["curobo_lift"]
        if len(names) >= 2:
            yield run, row, {k: names[k] for k in METHODS if k in names}


def trace(model, data, base, q):
    """Full-resolution wrist and palm positions in world mm. Orientations in SO(3)."""
    if q.ndim != 2 or len(q) < 2 or q.shape[1] != 29 or not np.isfinite(q).all():
        raise ValueError("Expected a finite G3 trajectory with 29 joints")
    wrist = model.body("right_arm_link7").id
    palm = model.body("right_hand_C_MC").id
    xyz = np.empty((len(q), 2, 3))
    quat = np.empty((len(q), 4))
    for i, pose in enumerate(q):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        xyz[i] = data.xpos[[wrist, palm]]
        quat[i] = data.xquat[palm]
    rot = Rotation.from_quat(np.roll(base[3:], -1))
    xyz = 1000 * (rot.apply(xyz.reshape(-1, 3)).reshape(xyz.shape) + base[:3])
    # Relative rotations are invariant to the constant world/base rotation.
    stats = {"frames": len(q), **path_lengths(q, xyz[:, 0], xyz[:, 1], quat)}
    return xyz, stats


def load_case(template, run, row, names):
    rel = relative_name(Path(row["source"]))
    tracks = {}
    for method, lift in names.items():
        plan = np.load(run / "traj_data" / method / rel, allow_pickle=True).item()
        if plan["approach_target"] != row["target"]:
            raise ValueError(f"Different approach target for {rel}")
        if not tracks:
            ref = plan
            spec = template.copy()
            apply_g3_posture(spec, ref["g3_posture"])
            model = spec.compile()
            data = mj.MjData(model)
            joint_names = [model.joint(i).name for i in range(model.njnt)]
            base = ref["g3_base_pose"].reshape(7)
        if list(plan["joint_names"]) != joint_names:
            raise ValueError(f"Unexpected joint order for {rel}")
        for key in (
            "g3_base_pose",
            "g3_obj_pose",
            "g3_posture",
            "g3_table_pose",
            row["target"] + "_qpos",
        ):
            np.testing.assert_allclose(plan[key], ref[key], atol=1e-6)
        np.testing.assert_allclose(
            plan["robot_pose"][0], ref["robot_pose"][0], atol=1e-4
        )
        xyz, stats = trace(model, data, base, plan["robot_pose"])
        target = plan[row["target"] + "_qpos"][0, :3]
        stats["goal_error_mm"] = float(np.linalg.norm(xyz[-1, 1] - 1000 * target))
        reported = row["curobo"] if method == "curobo" else row["planners"][method]
        np.testing.assert_allclose(
            stats["goal_error_mm"], reported["error_mm"], atol=0.01
        )
        tracks[method] = {"plan": (xyz, stats)}
        # Dexonomy attaches failed rollouts to traj_data, and writes successful
        # rollouts to succ_traj. Never substitute commands for measured states.
        if lift is not None:
            result = (
                np.load(run / "succ_traj" / method / rel, allow_pickle=True).item()
                if lift
                else plan
            )
            if "traj_state_qpos" in result:
                state = result["traj_state_qpos"]
                if state.ndim != 2 or state.shape[1] != 36:
                    raise ValueError(f"Unexpected MuJoCo state shape for {rel}")
                tracks[method]["sim"] = trace(model, data, base, state[:, :29])
    return tracks


def draw_page(run, row, names, tracks, page):
    fig = plt.figure(figsize=(12, 7.3))
    fig.text(
        0.05, 0.927, "G3 right wrist  /  " + row["target"], fontsize=19, weight="bold"
    )
    fig.text(0.95, 0.93, f"{run.name}     /     {page:02d}", ha="right", fontsize=11)
    source = Path(row["source"])
    fig.text(
        0.05,
        0.88,
        source.parents[2].name + "     " + source.stem,
        fontsize=10,
        color="#485769",
    )
    fig.text(
        0.95,
        0.88,
        "World coordinates in mm     /     o start    x end",
        ha="right",
        fontsize=10,
    )
    grid = fig.add_gridspec(
        2,
        3,
        width_ratios=[1, 1, 1.55],
        left=0.07,
        right=0.965,
        top=0.79,
        bottom=0.12,
        wspace=0.30,
        hspace=0.45,
    )
    points = np.concatenate([x[:, 0] for t in tracks.values() for x, _ in t.values()])
    lo, hi = points.min(axis=0), points.max(axis=0)
    mid = (lo + hi) / 2
    span = max(50, (hi - lo).max()) * 0.57
    for i, (kind, title) in enumerate(
        [("plan", "Planned approach"), ("sim", "MuJoCo rollout")]
    ):
        for j, axis in enumerate([1, 2]):
            ax = fig.add_subplot(grid[i, j])
            for method, t in tracks.items():
                if kind not in t:
                    continue
                p = t[kind][0][:, 0]
                _, color, style = METHODS[method]
                ax.plot(p[:, 0], p[:, axis], color=color, ls=style, lw=2)
                ax.plot(p[0, 0], p[0, axis], "o", color="#263548", ms=4)
                ax.plot(p[-1, 0], p[-1, axis], "x", color=color, ms=6, mew=1.5)
            ax.set(
                xlim=(mid[0] - span, mid[0] + span),
                ylim=(mid[axis] - span, mid[axis] + span),
                xlabel="X",
                ylabel="XYZ"[axis],
                aspect="equal",
            )
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_axisbelow(True)
            ax.grid(color="#dce2e9", lw=0.7)
            ax.set_title(["Top  /  XY", "Side  /  XZ"][j], loc="left", fontsize=10)
        ax = fig.add_subplot(grid[i, 2])
        ax.axis("off")
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.text(0, 1.04, title, fontsize=13, weight="bold")
        cols = [0.475, 0.65, 0.83, 0.99]
        for x, label in zip(cols, ["Wrist mm", "Palm mm", "Turn °", "Arm rad"]):
            ax.text(x, 0.85, label, ha="right", fontsize=9, color="#485769")
        for k, (method, t) in enumerate(tracks.items()):
            y = 0.69 - 0.20 * k
            label, color, style = METHODS[method]
            ax.plot([0, 0.071], [y, y], lw=2.5, ls=style, color=color)
            ax.text(0.09, y, label, fontsize=9, color=color, va="center")
            if kind == "sim":
                status = {
                    True: "Lift passed",
                    False: "Lift failed",
                    None: "Unevaluated",
                }[names[method]]
                ax.text(0.09, y - 0.083, status, fontsize=8, color="#485769")
            if kind in t:
                stats = t[kind][1]
                for x, key in zip(cols, ["wrist_mm", "palm_mm", "palm_deg", "arm_rad"]):
                    ax.text(
                        x,
                        y,
                        format(stats[key], ".2f" if key == "arm_rad" else ".1f"),
                        ha="right",
                        va="center",
                        fontsize=10,
                    )
    fig.text(
        0.05,
        0.032,
        "Turn = cumulative palm rotation    /    Arm = 7-joint Euclidean path length"
        "    /    RRTConnect and PRM use OMPL with Mink IK",
        fontsize=9,
        color="#485769",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", type=Path, nargs="+", help="Trusted plan_mogen_cpu output directories"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    cases = [case for run in args.runs for case in comparisons(run)]
    cases.sort(
        key=lambda c: (len(c[2]), sum(bool(ok) for ok in c[2].values())), reverse=True
    )
    if not cases:
        parser.error("No scenes with two or more plans for the same target")
    args.output.mkdir(parents=True, exist_ok=True)
    template = mj.MjSpec.from_file(str(config().hand.arm_hand.xml_path))
    with (
        PdfPages(args.output / "paths.pdf") as pdf,
        (args.output / "lengths.csv").open("w", newline="") as f,
    ):
        writer = None
        for page, (run, row, names) in enumerate(cases, 1):
            tracks = load_case(template, run, row, names)
            fig = draw_page(run, row, names, tracks, page)
            pdf.savefig(fig)
            if page == 1:
                fig.savefig(args.output / "preview.png", dpi=150)
            plt.close(fig)
            for method, t in tracks.items():
                for kind, (_, stats) in t.items():
                    record = dict(
                        page=page,
                        run=run.name,
                        source=row["source"],
                        target=row["target"],
                        method=method,
                        lift=names[method],
                        kind=kind,
                        **stats,
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
    print(f"{len(cases)} comparisons in {args.output}")


if __name__ == "__main__":
    main()
