"""Shared S options and reporting for the batch and streaming planners."""

import json
import os
import shutil
from collections import Counter
from pathlib import Path

from . import post_lift


def add_arguments(parser):
    post_lift.add_arguments(parser)
    group = parser.add_argument_group("S regrasp", "Run separately from post-lift motion.")
    group.add_argument("--regrasp", action="store_true", help="Enable regrasp (defaults to squeeze)")
    group.add_argument("--regrasp-mode", choices=("natural", "squeeze"),
                       help="Recover a natural miss/slip or induce a slip after a verified lift")
    group.add_argument("--regrasp-max-candidates", type=int, default=4,
                       help="Maximum distinct targets on the same object for natural recovery")


def configure(parser, args):
    if args.regrasp and args.regrasp_mode is None:
        args.regrasp_mode = "squeeze"
    args.regrasp = args.regrasp_mode is not None
    scene = getattr(args, "scene_mode", None) or os.environ.get("BODEX_SCENE_MODE")
    args.use_saved = scene == "clutter" and (args.regrasp_mode == "squeeze" or args.post_lift != "none")
    if args.regrasp and args.post_lift != "none":
        parser.error("Run --regrasp or --regrasp-mode separately from --post-lift motion")
    if args.regrasp and args.closure != "s":
        parser.error("Regrasp requires --closure s")
    if args.regrasp_max_candidates < 1:
        parser.error("--regrasp-max-candidates must be positive")
    try:
        args.post_lift_settings = post_lift.options(args)
    except ValueError as exc:
        parser.error(str(exc))


def summary(reports):
    return dict(inputs=len(reports), accepted=sum("file" in r for r in reports),
                failures=Counter(r["failure"] for r in reports if "failure" in r))


def log(args, stack):
    if not args.regrasp:
        return None
    root = args.output / "regrasp"
    root.mkdir()
    return stack.enter_context((root / "results.jsonl").open("w"))


def record(row, fp, *, args=None, tag=None):
    report = row.get("regrasp")
    if report is None:
        return
    if tag is not None:
        # The sampler may revisit one grasp many times. Keep both files of a
        # natural recovery with the same unique suffix, even on a failed lift.
        for field in ("file", "first_attempt"):
            if field in report:
                src = Path(report[field])
                dst = args.stream_dest / src.relative_to(args.output)
                dst = dst.with_name(dst.stem + tag + dst.suffix)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                report[field] = str(dst)
        if report["mode"] == "squeeze" and row.get("file"):
            report["input"] = row["file"]
    print(json.dumps(report, allow_nan=False), file=fp, flush=True)
