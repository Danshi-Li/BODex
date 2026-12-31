"""Bounded G3 scheduling. Only the coordinator for a grasp can start its retry."""

import multiprocessing as mp
import os
import time
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from concurrent.futures.process import BrokenProcessPool
from threading import BoundedSemaphore, Lock

import mujoco as mj
import numpy as np
import torch
from g3_pipeline import BatchQueue
from plan_mogen_mixed import gpu_assignments
from . import worker


def cores():
    n = len(os.sched_getaffinity(0))
    path = Path("/sys/fs/cgroup/cpu.max")
    if path.exists():
        quota, period = path.read_text().split()
        if quota != "max":
            n = min(n, max(1, int(quota) // int(period)))
    return n


def defaults(args):
    if args.gpu_workers is None:
        args.gpu_workers = torch.cuda.device_count()
    if args.batch_size is None:
        args.batch_size = 16
    if args.batch_wait is None:
        args.batch_wait = 0.30
    if args.eval_workers is None:
        args.eval_workers = max(1, cores() // 4)
    if args.cpu_workers is None:
        args.cpu_workers = max(1, cores() - args.gpu_workers - args.eval_workers)
    if min(args.cpu_workers, args.eval_workers) < 1 or args.gpu_workers < 0:
        raise ValueError("Invalid CPU, evaluation or GPU worker count")
    if args.gpu_workers and (args.batch_size < 2 or args.gpu_workers > torch.cuda.device_count()):
        raise ValueError("S requires batch size >= 2 and at most one worker per visible GPU")
    if args.schedule == "gpu-first" and not args.gpu_workers:
        raise ValueError("gpu-first needs a GPU")
    if (not args.evaluate or args.mode != "parallel" or args.table_clearance_mm != 1
            or args.target != "grasp"):
        raise ValueError("S requires parallel grasp planning, 1 mm table clearance and simulation")


def dispatch(seed, limit, choose, execute):
    """Keep the same alpha prefix when comparing different budgets."""
    if limit not in (1, 2, 3):
        raise ValueError("Attempt limit must be 1, 2 or 3")
    rng = np.random.default_rng(seed)
    attempts = []
    for i in range(limit):
        method = choose([a["method"] for a in attempts])
        attempt = dict(method=method, number=i + 1, alpha=float(rng.uniform(.05, .30)))
        t = time.perf_counter()
        execute(attempt)
        attempt["seconds"] = time.perf_counter() - t
        attempts.append(attempt)
        if attempt.get("failure", "").startswith("post_lift_"):
            break
        if "failure" not in attempt:
            if not (attempt["lift"] and attempt["sim_ok"] and attempt["table_clear"]):
                raise RuntimeError("Missing final simulation verdict")
            break
    return attempts


class Scheduler:
    """CPU owners retain the scene. Only plain records cross the CUDA boundary."""

    def __init__(self, stack, args, policy):
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        os.environ.update(DISABLE_GRASP_SYN="true", BODEX_FINGER_CLOSE_FRAC="0",
                          BODEX_CLOSE_PREGRASP_COLLISION="0", BODEX_IGNORE_NEAR_GRASP_COLLISION="1")
        self.args = args
        spawn = mp.get_context("spawn")
        cpu = mp.get_context("forkserver")
        cpu.set_forkserver_preload(["plan_mogen_mixed", "g3_s.worker"])
        cache = args.table_cache or args.output / ".table-cache"

        def pool(size, ctx=cpu, settings=(cache, policy)):
            return stack.enter_context(ProcessPoolExecutor(
                size, mp_context=ctx, initializer=worker.initialize, initargs=settings))

        owners = [pool(1) for _ in range(args.cpu_workers)]
        self._new_eval = lambda: pool(args.eval_workers)
        self._eval = self._new_eval()
        self._eval_lock = Lock()
        self.gpu = None
        slots = args.batch_size * args.gpu_workers
        self.capacity = BoundedSemaphore(slots)
        if slots:
            devices = spawn.SimpleQueue()
            for device in gpu_assignments(args.gpu_workers):
                devices.put(device)
            gpu = pool(args.gpu_workers, spawn, (None, args.batch_size, devices))
            self.gpu = BatchQueue(gpu, worker.batch, args.batch_size, args.batch_wait)
            stack.callback(self.gpu.close)
        # Several scenes can wait for CUDA or lift checks without blocking an owner.
        self.free = Queue()
        depth = min(8, 2 + (slots + len(owners) - 1) // len(owners))
        for _ in range(depth):
            for owner in owners:
                self.free.put(owner)
        self.width = self.free.qsize()
        self.coordinators = stack.enter_context(ThreadPoolExecutor(self.width))

    def simulate(self, data):
        """Lift check on the eval pool. A crashed worker (e.g. a MuJoCo segfault) breaks the whole pool: rebuild it and retry once."""
        for retry in range(2):
            pool = self._eval
            try:
                return pool.submit(worker.simulate, data).result()
            except BrokenProcessPool:
                with self._eval_lock:
                    if self._eval is pool:
                        print("eval pool broken: rebuilding", flush=True)
                        self._eval = self._new_eval()
                if retry:
                    raise

    def choose(self, used):
        if self.gpu is None:
            return ("trajopt", "vamp_trajopt", "trajopt")[len(used)]
        if self.args.schedule == "cpu-first":
            return ("trajopt", "vamp_trajopt", "curobo")[len(used)]
        if self.args.schedule == "gpu-first":
            return ("curobo", "trajopt", "vamp_trajopt")[len(used)]
        # Never wait for an occupied GPU while an untried CPU method is available.
        if "curobo" not in used and self.capacity.acquire(blocking=len(used) == 2):
            return "curobo"
        return "trajopt" if "trajopt" not in used else "vamp_trajopt"

    def process(self, source, output, limit):
        seed = zlib.crc32(str(source).encode(), self.args.seed)
        row = dict(source=str(source), seed=seed, attempts=[])
        owner = self.free.get()

        def call(fn, *values):
            return owner.submit(fn, source, *values).result()

        def execute(attempt):
            method = attempt["method"]
            attempt.update(family=method, plan_start=time.perf_counter())
            raw = None
            if method == "curobo":
                try:
                    meta, raw = self.gpu.submit((call(worker.record), attempt["alpha"])).result()
                    attempt.update(meta)
                finally:
                    if self.args.schedule == "auto":
                        self.capacity.release()
            stat, data = call(worker.candidate, attempt, (seed + attempt["number"]) % 2147483645, raw)
            attempt.update(stat, plan_seconds=time.perf_counter() - attempt["plan_start"])
            if data is None:
                return
            try:
                try:
                    meta, states, saved = self.simulate(data)
                except BrokenProcessPool:
                    attempt["failure"] = "sim_crash"   # the lift check crashed its worker twice: count the attempt as failed
                    return
                attempt.update(meta)
                if not meta["lift"]:
                    attempt["failure"] = "lift"
                    return
                attempt.update(call(worker.validate, attempt["alpha"], len(data["robot_pose"]), states))
            except (RuntimeError, mj.FatalError) as exc:
                if "mj_stackAlloc" not in str(exc):
                    raise
                attempt["failure"] = "sim_mj_stack"
                return
            if "failure" not in attempt:
                row["file"] = worker.publish(source, output, data, saved)
                row["selected"] = method

        try:
            row.update(call(worker.setup, seed, self.args.draws))
            if "failure" not in row:
                row["attempts"] = dispatch(seed, limit, self.choose, execute)
            return row
        finally:
            try:
                call(worker.release)
            finally:
                self.free.put(owner)

    def rows(self, sources, output, limit):
        pending = set()
        it = iter(sources)
        while True:
            while len(pending) < self.width:
                source = next(it, None)
                if source is None:
                    break
                pending.add(self.coordinators.submit(self.process, source, output, limit))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for result in done:
                yield result.result()


def run(sources, args, policy):
    with ExitStack() as stack:
        yield from Scheduler(stack, args, policy).rows(sources, args.output, args.max_attempts)
