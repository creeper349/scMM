"""Bound the amount of work queued during a parallel extraction step."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from operator import index
import os


def worker_count(workers):
    count = index(workers)
    if count < 0:
        raise ValueError("Parallel workers must be 0 (all CPU cores) or a positive integer.")
    if count == 0:
        return getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return count


def batches(items, size):
    iterator = iter(items)
    while batch := tuple(islice(iterator, size)):
        yield batch


def ordered_map(function, items, workers):
    """Yield results in input order with at most one queued batch per worker."""
    count = worker_count(workers)
    if count == 1:
        yield from map(function, items)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=count, thread_name_prefix="scmm-extract") as pool:
        pending = deque(pool.submit(function, item) for item in islice(iterator, count))
        while pending:
            yield pending.popleft().result()
            for item in islice(iterator, 1):
                pending.append(pool.submit(function, item))
