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


def _sample_grasps(scene_grasps, succ_count, n_sample, tag, per_key_cap=True):
    """Draw n_sample (grasp path, sample tag) pairs: keys with weight
    exp(-min(SCENE_N_CAP, N)), then grasps of each picked key uniformly.

    per_key_cap: weighted draw without replacement, each key at most once, or at most
    n_sample // n_new + 1 times when n_sample > n_new, n_new = number of keys with weight
    1 (no succ_traj yet; all keys if there are none). Otherwise keys are drawn with
    replacement."""
    if len(scene_grasps) == 0 or n_sample <= 0:
        return []
    scenes = sorted(scene_grasps)
    n_succ = np.array([succ_count.get(s, 0) for s in scenes])
    weight = np.exp(-np.minimum(SCENE_N_CAP, n_succ).astype(np.float64))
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
):
    with open(output_path, "a") as output_file:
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
        else:
            cmd = f"CUDA_VISIBLE_DEVICES={gpu_id} {python} example_grasp/plan_mogen_batch.py -c {manip_path} -f {save_folder} -m {save_mode} -t {task}"
        if not skip:
            cmd += " -k"
        subprocess.call(cmd, shell=True, stdout=output_file, stderr=output_file)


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
    if (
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
    for i, gpu_id in enumerate(args.gpu):
        new_manip_path = join_path(runinfo_folder, str(i) + "_config.yml")
        manip_config_data["world"]["start"] = int(original_start + (obj_num_lst[:i]).sum())
        manip_config_data["world"]["end"] = int(original_start + (obj_num_lst[: (i + 1)]).sum())
        write_yaml(manip_config_data, new_manip_path)

        output_path = join_path(runinfo_folder, str(i) + "_output.txt")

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
            ),
        )
        p.start()
        print(f"create process :{p.pid}")
        p_list.append(p)

    for p in p_list:
        p.join()
