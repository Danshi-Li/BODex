"""Offline slip and regrasp generation from a trusted, evaluated G3 S run."""

import argparse
import json
import multiprocessing as mp
import tempfile
from pathlib import Path
from time import perf_counter

import g3_cli


def generate(job):
    from g3_s.drop import generate as generate_one

    return generate_one(*job)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Evaluated S run with results.jsonl and options.json")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    options = json.loads((args.run / "options.json").read_text())
    # Restore run-specific side, assets and Dexonomy switches before imports.
    mode = argparse.ArgumentParser(add_help=False)
    g3_cli.add_arguments(mode)
    defaults = mode.parse_args([])
    g3_cli.apply(argparse.Namespace(**{k: options.get(k, v) for k, v in vars(defaults).items()}))

    # Import the simulation stack in the parent once. Keep its startup cost
    # separate from worker throughput, including for one-off CLI calls.
    from g3_s import worker
    from motion_policy import Policy

    policy = Policy(options["policy"])
    output = args.output.resolve()
    jobs = []
    for line in (args.run / "results.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "file" in row:
            path = Path(row["file"]).absolute()
            rel = worker.relative_name(Path(row["source"]))
            if not path.is_file():
                path = args.run.resolve() / "traj_data" / rel
            if not path.is_file():
                parser.error(f"Missing trajectory {path}")
            if options.get("stream_index"):
                rel = rel.with_name(path.name)
            last = (row.get("attempts") or [{}])[-1]
            key = last.get("approach_key") if last.get("sim_ok") and last.get("table_clear") else None
            jobs.append((path, output / "rollouts" / rel.with_suffix(".npz"), key))
    if not jobs or len({dest for _, dest, _ in jobs}) != len(jobs):
        parser.error("Expected unique accepted trajectories in results.jsonl")
    output.mkdir(parents=True)
    t = perf_counter()
    accepted = 0
    with (tempfile.TemporaryDirectory(prefix="g3-slip-") as cache,
          (output / "results.jsonl").open("w") as log,
          mp.get_context("fork").Pool(min(args.workers, len(jobs)), initializer=worker.initialize,
                                      initargs=(Path(cache), policy)) as pool):
        for report in pool.imap(generate, jobs):
            accepted += "file" in report
            print(json.dumps(report), file=log, flush=True)
            print(report["input"], report.get("failure", "ok"), round(report["seconds"], 2),
                  flush=True)
    wall = perf_counter() - t
    summary = dict(inputs=len(jobs), accepted=accepted, workers=min(args.workers, len(jobs)),
                   setup_s=t - start, wall_s=wall, elapsed_s=wall + t - start,
                   seconds_per_input=wall / len(jobs),
                   seconds_per_accepted=wall / accepted if accepted else None)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
