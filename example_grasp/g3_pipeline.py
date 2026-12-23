"""Bounded micro-batches. The CPU process owning a scene also handles its retry."""
import os
import time
from concurrent.futures import Future
from itertools import count
from queue import Empty, Queue
from threading import Thread

from cpu_g3 import Failure


class BatchQueue:
    def __init__(self, pool, solve, size, timeout):
        self.pool, self.solve = pool, solve
        self.size, self.timeout = size, timeout
        self.queue = Queue()
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def close(self):
        self.queue.put(None)
        self.thread.join()

    def submit(self, item):
        result = Future()
        self.queue.put((item, result))
        return result

    def _run(self):
        for batch_id in count():
            head = self.queue.get()
            if head is None:
                return
            batch = [head]
            end = time.monotonic() + self.timeout
            while len(batch) < self.size:
                try:
                    entry = self.queue.get(timeout=max(0, end - time.monotonic()))
                except Empty:
                    break
                if entry is None:
                    self.queue.put(None)
                    break
                batch.append(entry)
            items, replies = zip(*batch)
            try:
                pending = self.pool.submit(self.solve, batch_id, items)
            except Exception as exc:
                for reply in replies:
                    reply.set_exception(exc)
            else:
                pending.add_done_callback(lambda f, rs=replies: _deliver(f, rs))


def _deliver(future, replies):
    try:
        rows = future.result()
        if len(rows) != len(replies):
            raise RuntimeError("cuRobo returned an unexpected batch size")
    except BaseException as exc:
        for reply in replies:
            reply.set_exception(exc)
    else:
        for reply, row in zip(replies, rows):
            reply.set_result(row)


def generate_batch(batch_id, items, planner, size, detour):
    t = time.perf_counter()
    if size == 1:
        try:
            outputs = [planner(items[0], detour)]
        except Failure as exc:
            outputs = [str(exc)]
    else:
        outputs = planner(items, detour)
    meta = dict(gpu_device=os.environ["CUDA_VISIBLE_DEVICES"], batch_id=batch_id,
                batch_fill=len(items), gpu_pid=os.getpid(), batch_seconds=time.perf_counter()-t)
    return [(meta, data) for data in outputs]
