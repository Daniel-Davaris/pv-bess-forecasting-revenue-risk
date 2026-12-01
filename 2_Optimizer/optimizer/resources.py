import math
import os
from pathlib import Path

import psutil

GIB = 1024 ** 3

def _cgroup_dirs():
    try:
        line = next(line for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
        root = Path('/sys/fs/cgroup')
        current = root / line.split('::', 1)[1].lstrip('/')
        while current.is_relative_to(root):
            yield current
            if current == root:
                break
            current = current.parent
    except (OSError, StopIteration):
        return

def available_cpus():
    count = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
    if hasattr(os, 'sched_getaffinity'):
        count = min(count, len(os.sched_getaffinity(0)))
    for directory in _cgroup_dirs():
        try:
            quota, period = (directory / 'cpu.max').read_text().split()
            if quota != 'max':
                count = min(count, max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            pass
    return max(1, count)

def memory_status():
    memory = psutil.virtual_memory()
    total, available = memory.total, memory.available
    for directory in _cgroup_dirs():
        try:
            limit = (directory / 'memory.max').read_text().strip()
            if limit != 'max':
                limit = int(limit)
                current = int((directory / 'memory.current').read_text())
                total = min(total, limit)
                available = min(available, max(0, limit - current))
        except (OSError, ValueError):
            pass
    return {'total': total, 'available': available,
            'used_percent': 100 * (1 - available / total)}

def resource_plan(scenario_count, window_intervals, parallel=True, max_workers=None, fraction=0.9,
                  cpu_fraction=None):
    if not 0 < fraction <= 0.9:
        raise ValueError('Resource fraction must be greater than zero and at most 0.90.')
    cpu_fraction = fraction if cpu_fraction is None else cpu_fraction
    if not 0 < cpu_fraction <= 1:
        raise ValueError('CPU fraction must be greater than zero and at most 1.')
    if scenario_count < 1 or window_intervals < 1:
        raise ValueError('Scenario and window interval counts must be positive.')
    if max_workers is not None and (isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1):
        raise ValueError('MAX_WORKERS must be a positive integer or None.')
    cpus = available_cpus()
    cpu_budget = max(1, math.floor(cpus * cpu_fraction))
    memory = memory_status()
    reserve = math.ceil(memory['total'] * (1 - fraction))

    per_worker = max(512 * 1024 ** 2, 256 * 1024 ** 2 + window_intervals * 64 * 1024)

    memory_workers = max(0, (memory['available'] - reserve) // (2 * per_worker))
    if memory_workers < 1:
        raise MemoryError('Insufficient available RAM to start a worker while preserving the memory reserve.')
    workers = min(scenario_count, cpu_budget, memory_workers, max_workers or cpu_budget) if parallel else 1
    return {'workers': workers, 'available_cpus': cpus, 'cpu_budget': cpu_budget,
            'resource_fraction': fraction, 'cpu_fraction': cpu_fraction,
            'memory_total_bytes': memory['total'],
            'memory_available_bytes': memory['available'], 'memory_reserve_bytes': reserve,
            'estimated_worker_bytes': per_worker, 'memory_worker_budget': memory_workers}
