from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import shutil
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]
RESOURCE_FRACTION = .90
CPU_RESOURCE_FRACTION = .98
_worker_limits = threading.local()

def _positive_env(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value

def cpu_capacity():
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    cores = affinity
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        limit, period = quota.read_text().split()
        if limit != "max":
            cores = min(cores, max(1, int(limit) // int(period)))
    return cores

def cpu_budget():
    capacity = max(1, int(cpu_capacity() * CPU_RESOURCE_FRACTION))
    return min(capacity, _positive_env("EPF_CPU_THREADS", capacity))

CPU_THREADS = cpu_budget()
ARROW_THREADS = min(CPU_THREADS, _positive_env("EPF_ARROW_THREADS", CPU_THREADS))

def available_memory():
    import psutil
    available = psutil.virtual_memory().available
    limit_path = Path("/sys/fs/cgroup/memory.max")
    used_path = Path("/sys/fs/cgroup/memory.current")
    if limit_path.exists() and used_path.exists():
        limit = limit_path.read_text().strip()
        if limit != "max":
            available = min(available, max(0, int(limit) - int(used_path.read_text())))
    return available

def memory_capacity():
    import psutil
    capacity = psutil.virtual_memory().total
    path = Path('/sys/fs/cgroup/memory.max')
    if path.exists() and path.read_text().strip() != 'max':
        capacity = min(capacity, int(path.read_text()))
    return capacity

def memory_budget():

    import psutil
    budget = max(0, available_memory() - int(memory_capacity() * (1 - RESOURCE_FRACTION)))
    assigned = os.environ.get('EPF_MEMORY_BUDGET_BYTES')
    if assigned:
        budget = min(budget, max(0, int(assigned) - psutil.Process().memory_info().rss))
    budget = min(budget, getattr(_worker_limits, 'memory_bytes', budget))
    return budget

def subprocess_environment():

    threads = getattr(_worker_limits, 'cpu_threads', CPU_THREADS)
    env = dict(os.environ, EPF_CPU_THREADS=str(threads), EPF_ARROW_THREADS=str(threads))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = str(threads)
    return env

def configure_runtime():

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(CPU_THREADS)
    os.environ['NUMEXPR_MAX_THREADS'] = str(max(64, CPU_THREADS))
    os.environ.setdefault("NEMSEER_PYTHON", str(Path.home() / "venv_sub/bin/python"))
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=CPU_THREADS)
    import sys
    if 'numexpr' in sys.modules:
        module = sys.modules['numexpr']
        module.set_num_threads(min(CPU_THREADS, module.MAX_THREADS))
    import pyarrow as pa
    pa.set_cpu_count(ARROW_THREADS)
    pa.set_io_thread_count(ARROW_THREADS)
    return memory_report()

def notebook_setup(directory):

    import sys
    directory = (ROOT / directory).resolve()
    directory.relative_to(ROOT)
    os.chdir(directory)
    for path in (ROOT, directory, ROOT / "EPF/2_Features_build", ROOT / "EPF/5_Model"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    import importlib
    from EPF import variables
    from EPF.run_storage import ensure_run
    importlib.reload(variables)
    ensure_run(variables)
    print(f"Run: {variables.RUN_ID}\nArtifacts: {variables.RUN_DIR}")
    for relative in ("EPF/1_Dataset/Processed_data", "EPF/1_Dataset/Pre_processing/temporary_cache"):
        (ROOT / relative).mkdir(parents=True, exist_ok=True)
    return configure_runtime()

def finish_run_step(step):
    from EPF import variables
    from EPF.run_storage import record_step
    record_step(variables, step, 'complete')

def read_source_data(path, **kwargs):

    import pyarrow.parquet as pq
    from EPF import variables
    source_path = Path(path)
    if source_path.stem in {'6_1_predispatch_price', '6_2_predispatch_regionsum', '6_3_predispatch_interconnectorsoln', '7_1_pdpasa_regionsolution'}:
        import json
        receipt = source_path.with_suffix('.alignment.json')
        if not receipt.exists() or json.loads(receipt.read_text()).get('version') != 2:
            raise ValueError(f'{source_path.name} has unverified delivery alignment; run repair_forecast_sources.py before building features.')
    schema = pq.read_schema(path)
    index = schema.pandas_metadata['index_columns'][0]
    return read_parquet_float32(path, filters=[(index, '>=', variables.SOURCE_START_DATE),
                                              (index, '<', variables.SOURCE_END_DATE)], **kwargs)

def memory_report(label=None):
    import psutil
    report = {"cpu_threads": CPU_THREADS, "arrow_threads": ARROW_THREADS,
              "resource_target_percent": int(CPU_RESOURCE_FRACTION * 100),
              "memory_target_percent": int(RESOURCE_FRACTION * 100),
              "available_vcpus": cpu_capacity(),
              "memory_budget_gib": round(memory_budget() / 2**30, 2),
              "available_gib": round(available_memory() / 2**30, 2),
              "rss_gib": round(psutil.Process().memory_info().rss / 2**30, 2)}
    if label:
        print(f"{label}: {report}")
    return report

def install_memory_guard():

    return memory_report()

def release_memory():

    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError):
        pass

def _float32(frame):

    return frame.astype({name: "float32" for name, dtype in frame.dtypes.items()
                         if str(dtype) in ("float64", "Float64")})

def read_parquet_float32(path, columns=None, verbose=True, **kwargs):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=columns, use_pandas_metadata=True, **kwargs)
    schema = pa.schema([pa.field(field.name, pa.float32() if pa.types.is_float64(field.type)
                                else field.type, nullable=field.nullable)
                        for field in table.schema], metadata=table.schema.metadata)
    frame = table.cast(schema).to_pandas()
    if verbose:
        print(f"{Path(path).name}: {frame.shape[0]:,} rows x {frame.shape[1]:,} columns")
    return frame

def peek_parquet(path, rows=10):
    import pyarrow.parquet as pq
    if rows < 1:
        raise ValueError("rows must be positive")
    parquet = pq.ParquetFile(path)
    batch = next(parquet.iter_batches(batch_size=rows), None)
    return _float32(batch.to_pandas() if batch is not None else parquet.schema_arrow.empty_table().to_pandas())

def stream_transform_parquet(source, destination, transform, keep_source=True,
                             dedup_columns=False, batch_size=None, start=None, end=None):

    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(source)
    width = max(1, len(parquet.schema_arrow))

    rows = batch_size or max(1, min(65_536, int(memory_budget() * .02 / (width * 32))))
    if rows < 1:
        raise ValueError("batch_size must be positive")
    fd, name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    writer = None
    try:
        if start is not None or end is not None:
            import pyarrow.dataset as ds
            index = parquet.schema_arrow.pandas_metadata['index_columns'][0]
            predicate = None
            for value, lower in ((start, True), (end, False)):
                if value is not None:
                    bound = ds.field(index) >= value if lower else ds.field(index) < value
                    predicate = bound if predicate is None else predicate & bound
            batches = ds.dataset(source, format='parquet').scanner(filter=predicate, batch_size=rows).to_batches()
            total_rows = ds.dataset(source, format='parquet').count_rows(filter=predicate)
        else:
            batches = parquet.iter_batches(batch_size=rows, use_threads=True)
            total_rows = parquet.metadata.num_rows
        from EPF.progress import tqdm
        with tqdm(total=total_rows, desc=f'{destination.stem}: rows', unit='row') as bar:
            for batch in batches:
                frame = _float32(batch.to_pandas())
                if frame.empty:
                    continue
                if dedup_columns:
                    frame = frame.loc[:, ~frame.columns.duplicated()]
                extra = transform(frame)
                if not extra.index.equals(frame.index):
                    raise ValueError("A streamed transform must preserve the source row index")
                result = pd.concat([frame, extra], axis=1) if keep_source else extra
                if dedup_columns:
                    result = result.loc[:, ~result.columns.duplicated()]
                table = pa.Table.from_pandas(_float32(result), preserve_index=True)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="snappy")
                writer.write_table(table.cast(writer.schema))
                bar.update(len(frame))
        if writer is None:
            raise ValueError(f"No rows in {source}")
        writer.close()
        writer = None
        os.replace(temporary, destination)
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
    return destination

def working_array(path, dtype, mode, shape, order="C"):

    import numpy as np
    import math
    class RAMArray(np.ndarray):
        def flush(self):
            pass
    size = math.prod(shape) * np.dtype(dtype).itemsize
    if mode == "w+" and size <= memory_budget() * .50 and os.environ.get("EPF_MATRIX_STORAGE", "auto") != "disk":
        return np.empty(shape, dtype=dtype, order=order).view(RAMArray)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "w+" and size > shutil.disk_usage(path.parent).free * .9:
        raise OSError(f"Insufficient local disk for {size / 2**30:.1f} GiB matrix at {path}")
    return np.memmap(path, dtype=dtype, mode=mode, shape=shape, order=order)

def nemseer_python():
    path = Path(os.environ.get("NEMSEER_PYTHON", Path.home() / "venv_sub/bin/python")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Python 3.11 nemseer environment not found: {path}. Run setup_ec2.sh.")
    return str(path)

def parallel_plan(task_count, memory_per_worker_gib=4, max_workers=None, min_threads=4):

    if task_count < 1 or memory_per_worker_gib <= 0 or (max_workers is not None and max_workers < 1) or min_threads < 1:
        raise ValueError('Parallel resource estimates must be positive')
    memory_workers = max(1, int(memory_budget() / (memory_per_worker_gib * 2**30)))
    workers = min(task_count, max_workers or task_count, max(1, CPU_THREADS // min_threads), memory_workers)
    return workers, max(1, CPU_THREADS // workers)

def bounded_map(function, items, workers):

    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    if workers < 1:
        raise ValueError('workers must be positive')
    if workers == 1:
        for item in items:
            yield function(item)
        return
    iterator = iter(items)
    exhausted = object()
    worker_memory = memory_budget() // workers
    worker_threads = max(1, CPU_THREADS // workers)
    def run(item):
        _worker_limits.memory_bytes = worker_memory
        _worker_limits.cpu_threads = worker_threads
        return function(item)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api='blas'), ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        try:
            for _ in range(workers):
                item = next(iterator, exhausted)
                if item is exhausted:
                    break
                pending.add(pool.submit(run, item))
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)

                results = [future.result() for future in done]
                for result in results:
                    yield result
                    item = next(iterator, exhausted)
                    if item is not exhausted:
                        pending.add(pool.submit(run, item))
        finally:
            for future in pending:
                future.cancel()
