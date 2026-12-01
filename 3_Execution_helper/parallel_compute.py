import concurrent.futures
import gc
import os
import sys
from multiprocessing import get_context

from tqdm import tqdm

_WORKER_FUNCTION = None
_WORKER_DATA = None
_WORKER_STDOUT = None
_WORKER_STDERR = None

def _init_process_worker(function, data):
    global _WORKER_FUNCTION, _WORKER_DATA, _WORKER_STDOUT, _WORKER_STDERR

    _WORKER_FUNCTION = function
    _WORKER_DATA = data

    gc.disable()

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    _WORKER_STDOUT = open(os.devnull, "w")
    _WORKER_STDERR = open(os.devnull, "w")
    os.dup2(_WORKER_STDOUT.fileno(), 1)
    os.dup2(_WORKER_STDERR.fileno(), 2)
    sys.stdout = _WORKER_STDOUT
    sys.stderr = _WORKER_STDERR

def _run_process_worker_item(item_index):
    return _WORKER_FUNCTION(_WORKER_DATA[item_index])

def run_parallel(function, data):
    data = list(data)
    if not data:
        return []

    def starting_message(max_workers):
        print(f"os={sys.platform} cpu_count={os.cpu_count()} max_assigned_workers={max_workers}")

    def windows():
        if sys.platform == "win32":
            starting_message(max_workers=1)
            results = []
            for item in tqdm(data, desc="Processing..", unit="item", dynamic_ncols=True, position=0, leave=True):
                results.append(function(item))
            return results
    windows_results = windows()
    if windows_results is not None:
        return windows_results

    def linux():

        def calculate_number_of_workers():
            import psutil

            logical = psutil.cpu_count(logical=True)
            physical = psutil.cpu_count(logical=False)

            print(f"Logical: {logical}")
            print(f"Physical: {physical}")
            cpu_workers = physical-3
            number_of_workers = max(1, min(cpu_workers, len(data)))

            return number_of_workers

        number_of_workers = calculate_number_of_workers()

        starting_message(max_workers=number_of_workers)

        gc.collect()
        gc.freeze()

        mp_context = get_context("fork") if sys.platform.startswith("linux") else None
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=number_of_workers,
            mp_context=mp_context,
            initializer=_init_process_worker,
            initargs=(function, data),
        ) as executor:

            futures = {
                executor.submit(_run_process_worker_item, i): i for i in range(len(data))
            }

            results = [None] * len(data)
            progress = tqdm(total=len(data), desc="Processing..", unit="item", dynamic_ncols=True, position=0, leave=True)
            try:
                for future in concurrent.futures.as_completed(futures):
                    results[futures[future]] = future.result()
                    progress.update(1)
            finally:
                progress.close()

            return results
    return linux()