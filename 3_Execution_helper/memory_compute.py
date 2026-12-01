import gc
import os
import sys
import tempfile

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import resource  
except ImportError:  
    resource = None

from tqdm import tqdm

GiB = 1024 ** 3
MiB = 1024 ** 2

__all__ = [
    "install_memory_guard",
    "memory_report",
    "stream_transform_parquet",
    "read_parquet_float32",
    "peek_parquet",
    "safe_row_batch_size",
    "release_memory",
]

_DEFAULT_RESERVE_GB = 1.5

_MIN_HEADROOM = 1.5 * 1024 ** 3

_BATCH_TARGET_BYTES = 128 * 1024 ** 2
_BATCH_MAX_ROWS = 100_000
_BATCH_MIN_ROWS = 2_000

_WIDE_ROWGROUP_BYTES = 512 * 1024 ** 2
_COLBLOCK_TARGET_BYTES = 256 * 1024 ** 2

_GUARD_INSTALLED = False

def memory_report(tag=""):

    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    prefix = f"[{tag}] " if tag else ""
    print(
        f"{prefix}RAM total={vm.total / GiB:.1f}G "
        f"used={vm.used / GiB:.1f}G avail={vm.available / GiB:.1f}G "
        f"| this kernel rss={rss / GiB:.2f}G"
    )
    return vm.available

def install_memory_guard(reserve_gb=_DEFAULT_RESERVE_GB, verbose=True):

    global _GUARD_INSTALLED

    vm = psutil.virtual_memory()

    current = psutil.Process().memory_info().vms
    reserve = int(reserve_gb * GiB)

    cap = int(max(vm.total - reserve, current + _MIN_HEADROOM))

    if verbose and vm.available < _MIN_HEADROOM:
        print(
            f"[memory_guard] WARNING: only {vm.available / GiB:.1f}G RAM free. "
            f"Close other notebook kernels / apps before running heavy cells - "
            f"even bounded processing needs ~1-2G of headroom."
        )

    if resource is None or not sys.platform.startswith("linux"):
        if verbose:
            print(
                f"[memory_guard] {sys.platform}: hard cap unsupported; "
                f"rely on the streaming helpers to stay within RAM."
            )
        _GUARD_INSTALLED = True
        return None

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)

    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))

    _GUARD_INSTALLED = True
    if verbose:
        print(
            f"[memory_guard] hard cap {cap / GiB:.1f}G virtual on this kernel "
            f"(total RAM {vm.total / GiB:.1f}G, {vm.available / GiB:.1f}G free now). "
            f"Runaway allocations fail cleanly; bounded streaming keeps normal "
            f"work well under this."
        )
    return cap

def _row_nbytes(schema):

    total = 0
    for field in schema:
        t = field.type
        if pa.types.is_floating(t) or pa.types.is_integer(t):
            total += 8
        elif pa.types.is_boolean(t):
            total += 1
        elif pa.types.is_timestamp(t) or pa.types.is_date(t):
            total += 8
        else:
            total += 16  
    return max(total, 1)

def safe_row_batch_size(path, n_cols_out=0):

    pf = pq.ParquetFile(path)
    row_bytes = _row_nbytes(pf.schema_arrow) + n_cols_out * 4

    target = min(_BATCH_TARGET_BYTES, max(psutil.virtual_memory().available * 0.05, 64 * MiB))
    rows = int(target / row_bytes)
    rows = int(np.clip(rows, _BATCH_MIN_ROWS, min(_BATCH_MAX_ROWS, pf.metadata.num_rows or _BATCH_MIN_ROWS)))
    return rows

def _downcast_float64(df):

    f64 = df.select_dtypes(include=["float64"]).columns
    for c in f64:
        df[c] = df[c].astype(np.float32)
    return df

def peek_parquet(path, n_rows=10, to_float32=True):

    pf = pq.ParquetFile(path, pre_buffer=False, memory_map=False)
    batch = next(pf.iter_batches(batch_size=n_rows, use_threads=False))
    df = batch.to_pandas()
    if to_float32:
        _downcast_float64(df)
    return df

def stream_transform_parquet(
    in_path,
    out_path,
    transform=None,
    keep_source=True,
    to_float32=True,
    dedup_columns=False,
    batch_rows=None,
    verbose=True,
):

    pf = pq.ParquetFile(in_path, pre_buffer=False, memory_map=False)
    md = pf.metadata
    max_rg_bytes = max(
        (md.row_group(i).total_byte_size for i in range(md.num_row_groups)), default=0
    )

    if batch_rows is None:
        batch_rows = safe_row_batch_size(in_path)

    if max_rg_bytes > _WIDE_ROWGROUP_BYTES:
        if verbose:
            print(
                f"[stream] {os.path.basename(in_path)}: {md.num_rows:,} rows x "
                f"{md.num_columns} cols, largest row group {max_rg_bytes / GiB:.2f}G "
                f"-> column-block strategy (bounded regardless of free RAM)"
            )
        return _stream_columnblock(
            pf, in_path, out_path, transform, keep_source, to_float32,
            dedup_columns, batch_rows, max_rg_bytes, verbose,
        )

    if verbose:
        batch_gb = batch_rows * _row_nbytes(pf.schema_arrow) / GiB
        print(
            f"[stream] {os.path.basename(in_path)}: {md.num_rows:,} rows x "
            f"{md.num_columns} cols -> row batches of {batch_rows:,} rows "
            f"(~{batch_gb:.2f}G materialised/batch)"
        )
    return _stream_rowbatch(
        pf, out_path, transform, keep_source, to_float32, dedup_columns,
        batch_rows, md.num_rows, verbose,
    )

def _apply_transform(df, transform, keep_source):

    new = transform(df) if transform is not None else None
    if keep_source and new is not None and len(new.columns):
        return pd.concat([df, new], axis=1)
    if keep_source:
        return df
    return new if new is not None else df.iloc[:, :0]

def _stream_rowbatch(
    pf, out_path, transform, keep_source, to_float32, dedup_columns,
    batch_rows, n_rows, verbose,
):
    writer = None
    columns_out = None
    written = 0
    try:
        batches = pf.iter_batches(batch_size=batch_rows, use_threads=False)
        total_batches = max(1, -(-n_rows // batch_rows))  
        for rb in tqdm(
            batches,
            total=total_batches,
            desc="Streaming..",
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            disable=not verbose,
        ):
            df = rb.to_pandas()
            if to_float32:
                _downcast_float64(df)
            if dedup_columns:
                df = df.loc[:, ~df.columns.duplicated()]

            out = _apply_transform(df, transform, keep_source)

            if columns_out is None:
                columns_out = list(out.columns)
            else:
                out = out.reindex(columns=columns_out)

            table = pa.Table.from_pandas(out, preserve_index=True)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)

            written += len(out)
            del df, out, table, rb
            gc.collect()
    finally:
        if writer is not None:
            writer.close()

    if verbose:
        print(f"[stream] wrote {written:,} rows -> {out_path}")
    return written

def _stream_columnblock(
    pf, in_path, out_path, transform, keep_source, to_float32,
    dedup_columns, batch_rows, max_rg_bytes, verbose,
):
    schema = pf.schema_arrow
    n_rows = pf.metadata.num_rows

    pandas_meta = schema.pandas_metadata
    index_cols = []
    if pandas_meta:
        index_cols = [c for c in pandas_meta.get("index_columns", []) if isinstance(c, str)]

    all_names = [f.name for f in schema]
    data_cols = [c for c in all_names if c not in index_cols]
    if dedup_columns:
        seen, deduped = set(), []
        for c in data_cols:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        data_cols = deduped

    bytes_per_col = max_rg_bytes / max(len(all_names), 1)
    block_cols = int(np.clip(_COLBLOCK_TARGET_BYTES / max(bytes_per_col, 1), 1, len(data_cols)))
    blocks = [data_cols[i:i + block_cols] for i in range(0, len(data_cols), block_cols)]

    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    tmpdir = tempfile.mkdtemp(prefix="mc_colblock_", dir=out_dir)
    part_paths = []
    written = 0
    try:

        for bi, block in enumerate(tqdm(
            blocks, desc="Split cols", unit="block", dynamic_ncols=True,
            leave=False, disable=not verbose,
        )):
            part = os.path.join(tmpdir, f"part_{bi:04d}.parquet")
            w = None
            for rb in pf.iter_batches(batch_size=batch_rows, columns=index_cols + block, use_threads=False):
                d = rb.to_pandas()  
                if to_float32:
                    _downcast_float64(d)
                t = pa.Table.from_pandas(d, preserve_index=bool(index_cols))
                if w is None:
                    w = pq.ParquetWriter(part, t.schema)
                w.write_table(t)
                del d, t, rb
            if w is not None:
                w.close()
            part_paths.append(part)
            gc.collect()

        part_files = [pq.ParquetFile(p, memory_map=False) for p in part_paths]
        n_groups = part_files[0].metadata.num_row_groups
        writer = None
        columns_out = None
        for gi in tqdm(
            range(n_groups), desc="Merge rows", unit="batch",
            dynamic_ncols=True, leave=True, disable=not verbose,
        ):
            frames = [pfp.read_row_group(gi).to_pandas() for pfp in part_files]
            df = pd.concat(frames, axis=1)
            del frames

            out = _apply_transform(df, transform, keep_source)
            if columns_out is None:
                columns_out = list(out.columns)
            else:
                out = out.reindex(columns=columns_out)

            table = pa.Table.from_pandas(out, preserve_index=bool(index_cols))
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema)
            else:
                table = table.cast(writer.schema)
            writer.write_table(table)

            written += len(out)
            del df, out, table
            gc.collect()
        if writer is not None:
            writer.close()
    finally:
        for p in part_paths:
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

    if verbose:
        print(f"[stream] wrote {written:,} rows -> {out_path}")
    return written

def read_parquet_float32(path, columns=None, to_float32=True, verbose=True):

    pf = pq.ParquetFile(path, pre_buffer=False, memory_map=False)
    n_rows = pf.metadata.num_rows
    ncol = len(columns) if columns is not None else pf.metadata.num_columns
    est_final = n_rows * ncol * (4 if to_float32 else 8)

    avail = psutil.virtual_memory().available
    if est_final > avail - _DEFAULT_RESERVE_GB * GiB:
        raise MemoryError(
            f"{os.path.basename(path)} needs ~{est_final / GiB:.1f}G as "
            f"{'float32' if to_float32 else 'float64'} but only "
            f"{avail / GiB:.1f}G is free. Process it with "
            f"stream_transform_parquet() instead of loading it whole."
        )

    read_columns = columns
    if columns is not None:
        idx_cols = [
            c for c in (pf.schema_arrow.pandas_metadata or {}).get("index_columns", [])
            if isinstance(c, str)
        ]
        read_columns = list(columns) + [c for c in idx_cols if c not in columns]

    batch_rows = safe_row_batch_size(path)
    parts = []
    for rb in tqdm(
        pf.iter_batches(batch_size=batch_rows, columns=read_columns, use_threads=False),
        total=max(1, -(-n_rows // batch_rows)),
        desc="Loading..",
        unit="batch",
        dynamic_ncols=True,
        leave=True,
        disable=not verbose,
    ):
        df = rb.to_pandas()
        if to_float32:
            _downcast_float64(df)
        parts.append(df)
    out = pd.concat(parts, axis=0)
    del parts
    gc.collect()
    return out

def release_memory(verbose=True):

    import ctypes
    import types

    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:
        ip = None

    cleared = 0
    if ip is not None:
        keep_types = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)
        for name in [n for n in list(ip.user_ns) if not n.startswith("_")]:
            obj = ip.user_ns[name]
            if isinstance(obj, keep_types):
                continue
            try:
                del ip.user_ns[name]
                cleared += 1
            except Exception:
                pass

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass  

    if verbose:
        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss
        print(
            f"[release_memory] cleared {cleared} variable(s); kernel rss "
            f"{rss / GiB:.2f}G, {vm.available / GiB:.1f}G RAM free now"
        )
