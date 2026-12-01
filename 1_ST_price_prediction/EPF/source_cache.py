from pathlib import Path
import os
import hashlib
import json
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

STEP = pd.Timedelta(minutes=5)

def file_stamp(path):
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}

def local_snapshot_state(paths, loader=None):

    state = {str(Path(path).resolve()): file_stamp(path) for path in paths}
    if loader is not None:
        import inspect
        try:
            code = inspect.getsource(loader)
        except (TypeError, OSError):
            code = f'{type(loader).__module__}.{type(loader).__qualname__}'
        state['__processor__'] = {'sha256': hashlib.sha256(code.encode()).hexdigest()}
    return state

def load_snapshot_receipt(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}

def identical_files(first, second):

    first, second = Path(first), Path(second)
    if not first.exists() or first.stat().st_size != second.stat().st_size:
        return False
    with first.open('rb') as a, second.open('rb') as b:
        return hashlib.file_digest(a, 'sha256').digest() == hashlib.file_digest(b, 'sha256').digest()

def requested_months(start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError('Source start must precede the exclusive end')
    return pd.period_range(start.to_period('M'), (end - pd.Timedelta(nanoseconds=1)).to_period('M'), freq='M')

def month_missing(index, month):
    month = pd.Period(month, freq='M')
    return pd.date_range(month.start_time, (month+1).start_time,
                         freq=STEP, inclusive='left').difference(index)

def save_month_receipt(path, receipts, month, index, status='fetched', evidence=None):

    from EPF.run_storage import atomic_text
    missing = month_missing(index, month)
    ranges = []
    for stamp in missing:
        if ranges and stamp == pd.Timestamp(ranges[-1][1]):
            ranges[-1][1] = (stamp + STEP).isoformat()
        else:
            ranges.append([stamp.isoformat(), (stamp + STEP).isoformat()])
    receipts[str(month)] = {
        'status': status, 'missing_ranges': ranges,
        'checked_at': pd.Timestamp.now(tz='UTC').isoformat(),
        'evidence': evidence,
    }
    atomic_text(Path(path).with_suffix('.monthly_coverage.json'),
                json.dumps({'version': 1, 'months': receipts}, indent=2) + '\n')

def load_month_receipts(path):
    receipt = load_snapshot_receipt(Path(path).with_suffix('.monthly_coverage.json'))
    if isinstance(receipt, dict) and receipt.get('version') == 1 and isinstance(receipt.get('months'), dict):
        return receipt['months']
    return {}

def checked_month(receipt, month, index, has_storage):

    if not isinstance(receipt, dict) or receipt.get('status') not in ('fetched', 'unavailable'):
        return False
    if receipt['status'] == 'fetched' and not has_storage:
        return False
    missing = month_missing(index, month)
    try:
        ranges = receipt['missing_ranges']
        if not isinstance(ranges, list):
            return False
        acknowledged = np.zeros(len(missing), dtype=bool)
        for lo, hi in ranges:
            lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
            period = pd.Period(month, freq='M')
            if not period.start_time <= lo < hi <= (period+1).start_time:
                return False
            acknowledged |= (missing >= lo) & (missing < hi)
        return bool(acknowledged.all())
    except (KeyError, TypeError, ValueError):
        return False

def archive_definitively_missing(error):

    return 'MMSDM archive: no file for ' in str(error)

def legacy_month_attempts(path, logs):

    import re
    path = Path(path)
    found = {}
    for log in sorted(map(Path, logs)):
        try:
            started = pd.to_datetime(log.parent.name, format='%Y%m%dT%H%M%S.%fZ', utc=True).timestamp()
            events = [json.loads(line) for line in log.with_suffix('.progress.jsonl').read_text().splitlines()]
            sources = [e['desc'] for e in events if e.get('action') == 'open' and e.get('unit') == 'month']
            output = log.read_text()
            starts = list(re.finditer(r'^\s*1/\d+ \d{4}-\d{2} (?:skipping|fetching)', output, re.M))
            if len(starts) != len(sources):
                continue
            for i, source in enumerate(sources):
                if source != path.stem:
                    continue
                block = output[starts[i].start():starts[i+1].start() if i+1 < len(starts) else len(output)]
                for line in block.splitlines():
                    match = re.match(r'^\s*(\d{4}-\d{2}) saved; existing raw download caches retained\.$', line)
                    if match:
                        month = match[1]
                        part = path.parent / f'{path.stem}_parts' / f'{month}.parquet'
                        if (path.exists() and path.stat().st_mtime >= started) or part.exists():
                            found[month] = ('fetched', str(log))
                    match = re.match(r'^\s*(\d{4}-\d{2}) SKIPPED .*', line)
                    if match and archive_definitively_missing(line):
                        found[match[1]] = ('unavailable', str(log))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found

def cached_index(path, start=None, end=None):

    path = Path(path)
    if not path.exists():
        return pd.DatetimeIndex([])
    try:
        parquet = pq.ParquetFile(path)
        indices = (parquet.schema_arrow.pandas_metadata or {}).get('index_columns', [])
        if len(indices) != 1 or not isinstance(indices[0], str):
            raise ValueError('expected a stored datetime index')
        index_name = indices[0]
        columns = [c for c in parquet.schema_arrow.names if c != index_name]
        if not columns:
            return pd.DatetimeIndex([])
        sample = list(dict.fromkeys(columns[i] for i in np.linspace(0, len(columns)-1, min(100,len(columns))).astype(int)))

        import pyarrow.dataset as ds
        predicate = None
        for value, lower in ((start, True), (end, False)):
            if value is not None:
                bound = ds.field(index_name) >= pd.Timestamp(value) if lower else ds.field(index_name) < pd.Timestamp(value)
                predicate = bound if predicate is None else predicate & bound
        pieces = []
        unconfirmed = []
        for batch in ds.dataset(path, format='parquet').scanner(
            columns=[index_name, *sample], filter=predicate, batch_size=8192,
            batch_readahead=1, fragment_readahead=1,
        ).to_batches():
            frame = batch.to_pandas()
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError('source index must contain timestamps')
            present = frame.notna().any(axis=1)
            pieces.append(frame.index[present])
            if len(sample) < len(columns):
                unconfirmed.append(frame.index[~present])
        candidates = pd.DatetimeIndex(np.concatenate([p.to_numpy() for p in unconfirmed])).unique() if unconfirmed else pd.DatetimeIndex([])
        if len(candidates):
            remaining = [c for c in columns if c not in sample]
            for batch in ds.dataset(path, format='parquet').scanner(
                columns=[index_name, *remaining], filter=ds.field(index_name).isin(candidates),
                batch_size=2048, batch_readahead=1, fragment_readahead=1,
            ).to_batches():
                frame = batch.to_pandas()
                pieces.append(frame.index[frame.notna().any(axis=1)])
        return pd.DatetimeIndex(np.concatenate([p.to_numpy() for p in pieces])).unique().sort_values() if pieces else pd.DatetimeIndex([])
    except Exception as error:
        raise RuntimeError(f'Cannot read source cache {path}; file preserved, no replacement or download attempted. Repair or restore this file before retrying.') from error

def prepare_local_source(path, start, end, *, monthly=False, audit_dir=None):

    from EPF.run_storage import atomic_text
    path = Path(path)

    index = cached_index(path, start, end)
    if monthly:
        parts_dir = path.parent / f'{path.stem}_parts'
        parts = {str(month): parts_dir / f'{month}.parquet'
                 for month in requested_months(start, end)
                 if (parts_dir / f'{month}.parquet').exists()}
        if parts:
            print(f'LOCAL ONLY {path.name}: merging {len(parts)} saved monthly parts.', flush=True)
            merge_month_parts(path, parts)
            for part in parts.values():
                part.unlink()
            if not any(parts_dir.iterdir()):
                parts_dir.rmdir()
            index = cached_index(path, start, end)
    if not path.exists() or not len(index):
        raise FileNotFoundError(f'No usable local data for {path.name} in {start} to {end}. '
                                'Downloads are disabled; existing files were preserved.')
    expected = pd.date_range(pd.Timestamp(start).ceil('5min'), end, freq=STEP, inclusive='left')
    missing = expected.difference(index)
    report = {'source': str(path.resolve()), 'mode': 'local_only', 'downloads': 0,
              'requested_start': pd.Timestamp(start).isoformat(), 'requested_end_exclusive': pd.Timestamp(end).isoformat(),
              'available_start': index.min().isoformat(), 'available_last': index.max().isoformat(),
              'available_timestamps': len(index), 'missing_timestamps': len(missing),
              'first_missing': missing[0].isoformat() if len(missing) else None,
              'file': file_stamp(path)}
    from EPF.source_availability import availability_notes
    report['availability_notes'] = availability_notes(path, start, end)
    report['missing_timestamp_interpretation'] = (
        'Local coverage gaps are not proof of upstream unavailability. '
        'Field-only blanks do not exempt other fields or timestamps from fetching.')
    if audit_dir is not None:
        atomic_text(Path(audit_dir) / f'{path.stem}.json', json.dumps(report, indent=2) + '\n')
    print(f'LOCAL ONLY {path.name}: {len(index):,} available timestamps; '
          f'{len(missing):,} missing timestamps left unchanged; no downloads.', flush=True)
    return path

def covers(index, start, end, allow_month_boundary=False, unavailable_ranges=()):
    expected = pd.date_range(pd.Timestamp(start).ceil('5min'), pd.Timestamp(end), freq=STEP, inclusive='left')
    missing = expected.difference(index)
    for lo, hi in unavailable_ranges:
        missing = missing[(missing < pd.Timestamp(lo)) | (missing >= pd.Timestamp(hi))]
    if allow_month_boundary and len(missing):

        boundary = ((missing.day == 1) & (missing == missing.normalize())
                    & (missing + STEP).isin(index))
        missing = missing[~boundary]
    return not len(missing)

def missing_month_ranges(index, start, end, unavailable_ranges=()):

    ranges = []
    for month in requested_months(start, end):
        lo = max(pd.Timestamp(start), month.start_time)
        hi = min(pd.Timestamp(end), (month+1).start_time)
        if covers(index, lo, hi, unavailable_ranges=unavailable_ranges):
            continue
        if ranges and ranges[-1][1] == lo:
            ranges[-1] = (ranges[-1][0], hi)
        else:
            ranges.append((lo, hi))
    return ranges

def preserve_merge(old, new):

    if not isinstance(new.index, pd.DatetimeIndex) or new.index.hasnans:
        raise ValueError('Downloaded data must have a non-null datetime index')
    if new.index.has_duplicates or (old is not None and old.index.has_duplicates):
        raise ValueError('Duplicate source timestamps: cache preserved; resolve duplicates before merging')
    if old is None:
        return new.sort_index()
    if not isinstance(old.index, pd.DatetimeIndex):
        raise ValueError('Existing source must have a datetime index')
    return old.combine_first(new).sort_index()

def atomic_parquet(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.stem + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        frame.to_parquet(temporary)

        if pq.ParquetFile(temporary).metadata.num_rows != len(frame):
            raise RuntimeError('Incomplete temporary source output; existing cache preserved')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)

def merge_month_parts(destination, parts):

    destination = Path(destination)
    if not parts:
        return
    old_file = pq.ParquetFile(destination) if destination.exists() else None
    schemas = ([old_file.schema_arrow] if old_file is not None else []) + [pq.read_schema(p) for p in parts.values()]
    fields = []

    for schema in schemas:
        idx = schema.pandas_metadata['index_columns'][0]
        fields.append(pa.schema([field for field in schema if field.name != idx]))
    data_schema = pa.unify_schemas(fields, promote_options='permissive')
    data_columns = data_schema.names

    def old_months():
        if old_file is None:
            return
        current, frames, previous = None, [], None
        for batch in old_file.iter_batches(batch_size=2048):
            frame = batch.to_pandas()
            if not isinstance(frame.index, pd.DatetimeIndex) or not frame.index.is_monotonic_increasing or frame.index.has_duplicates:
                raise ValueError('Existing source index must be sorted and unique; cache preserved')
            if len(frame) and previous is not None and frame.index[0] <= previous:
                raise ValueError('Existing source index must be sorted and unique; cache preserved')
            if len(frame):
                previous = frame.index[-1]
            periods = frame.index.to_period('M')
            for period in periods.unique():
                key = str(period)
                if key != current and frames:
                    yield current, pd.concat(frames)
                    frames = []
                current = key
                frames.append(frame.loc[periods == period])
        if frames:
            yield current, pd.concat(frames)

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.stem + '.', suffix='.tmp', dir=destination.parent)
    os.close(fd)
    writer = None
    rows_written = 0
    additions = iter(sorted(parts))
    old_iterator = iter(old_months())
    old = None
    added = None
    try:
        old = next(old_iterator, None)
        added = next(additions, None)
        while old is not None or added is not None:
            month = min(key for key in (old[0] if old is not None else None, added) if key is not None)
            old_frame = old[1] if old is not None and old[0] == month else None
            new_frame = pd.read_parquet(parts[added]) if added == month else None
            if new_frame is not None and len(new_frame):
                if not (new_frame.index.to_period('M') == pd.Period(month)).all():
                    raise ValueError(f'Month part {parts[added]} contains dates from another month')
            frame = old_frame if new_frame is None else preserve_merge(old_frame, new_frame)
            if frame is not None and len(frame):
                frame = frame.reindex(columns=data_columns)
                frame.index.name = 'Date'
                table = pa.Table.from_pandas(frame, preserve_index=True)
                target = pa.schema([*data_schema, pa.field('Date', table.schema.field('Date').type)], metadata=table.schema.metadata)
                table = table.cast(target)
                if writer is None:
                    writer = pq.ParquetWriter(name, table.schema)
                else:
                    table = table.cast(writer.schema)
                writer.write_table(table)
                rows_written += len(frame)
            if old is not None and old[0] == month:
                old = next(old_iterator, None)
            if added == month:
                added = next(additions, None)
        if writer is None:
            raise ValueError('No source data to merge; existing cache preserved')
        writer.close()
        writer = None
        metadata = pq.ParquetFile(name).metadata
        if metadata.num_rows != rows_written or (old_file is not None and rows_written < old_file.metadata.num_rows):
            raise RuntimeError('Merge would lose existing source rows; cache preserved')
        os.replace(name, destination)
    finally:
        if writer is not None:
            writer.close()
        if old_file is not None:
            old_file.close()
        Path(name).unlink(missing_ok=True)
