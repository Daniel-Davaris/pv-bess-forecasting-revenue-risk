from pathlib import Path
import csv

import pandas as pd

DATASET = Path(__file__).resolve().parent / '1_Dataset'
NOTES_PATH = DATASET / 'source_availability_notes.csv'

def availability_notes(path, start, end):

    with NOTES_PATH.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return [row for row in rows if row['source'] == Path(path).stem
            and pd.Timestamp(row['start']) < pd.Timestamp(end)
            and pd.Timestamp(row['end_exclusive']) > pd.Timestamp(start)]

def confirmed_missing_ranges(path, start, end, *, retry_known_gaps=False):

    if retry_known_gaps:
        return []
    return [(max(pd.Timestamp(row['start']), pd.Timestamp(start)),
             min(pd.Timestamp(row['end_exclusive']), pd.Timestamp(end)))
            for row in availability_notes(path, start, end)
            if row['scope'] == 'timestamps'
            and row['status'] == 'confirmed_upstream_unavailable'
            and row['automatic_retry'] == 'skip_until_explicit_retry'
            and row['evidence'].strip()]

def contiguous_ranges(index):
    ranges = []
    step = pd.Timedelta(minutes=5)
    for stamp in index:
        if ranges and stamp == ranges[-1][1]:
            ranges[-1][1] = stamp + step
        else:
            ranges.append([stamp, stamp + step])
    return ranges

def write_coverage_report(start='2018-01-01', end='2026-08-01'):

    import json
    from EPF.feature_cache import SOURCES
    from EPF.progress import tqdm
    from EPF.run_storage import atomic_text
    from EPF.source_cache import cached_index, load_month_receipts, file_stamp
    names = list(dict.fromkeys(n for values in SOURCES.values() for n in values))
    expected = pd.date_range(start, end, freq='5min', inclusive='left')
    rows, stamps = [], {}
    for name in tqdm(names, desc='Source availability audit', unit='source'):
        path = DATASET / 'Processed_data' / f'{name}.parquet'
        before = file_stamp(path)
        index = cached_index(path, start, end)
        missing = expected.difference(index)
        receipts = load_month_receipts(path)
        stamps[name] = before
        for lo, hi in contiguous_ranges(missing):
            receipt = receipts.get(str(lo.to_period('M')), {})
            acknowledged = any(pd.Timestamp(a) <= lo and hi <= pd.Timestamp(b)
                               for a, b in receipt.get('missing_ranges', []))
            status, retry = 'unverified_local_gap', 'eligible_if_downloads_enabled'
            reason = 'Missing locally; this does not establish upstream unavailability.'
            evidence = str(path.relative_to(DATASET))
            if acknowledged:
                status, retry = 'previously_checked_gap', 'skip_until_explicit_retry'
                reason = ('Existing monthly receipt prevents repeating the same attempt. '
                          'A monthly archive miss or a completed fetch does not prove a boundary gap is irrecoverable.')
                evidence = str(path.with_suffix('.monthly_coverage.json').relative_to(DATASET))
            elif lo.day == 1 and lo == lo.normalize() and hi-lo == pd.Timedelta(minutes=5):
                status, retry = 'opening_boundary_gap', 'skip_known_month_boundary'
                reason = 'Existing NEMOSIS lower-bound omission; potentially recoverable from the preceding archive, not an upstream blank.'
            elif name == '5_weather':
                status, retry = 'local_snapshot_boundary', 'skip_unchanged_local_snapshot'
                reason = 'Hourly CSV snapshot ends at 2026-07-31 23:00; the five-minute resample stops there. Not proof of absent hourly observations.'
            if lo >= pd.Timestamp('2026-07-01') and name != '5_weather':
                status, retry = 'not_cached', 'eligible_if_downloads_enabled'
                reason = 'July is outside the prepared pipeline window (exclusive end 2026-07-01). Do not label it upstream-unavailable.'
            rows.append(dict(source=name, start=lo.isoformat(), end_exclusive=hi.isoformat(),
                             missing_5min_timestamps=int((hi-lo)/pd.Timedelta(minutes=5)),
                             status=status, automatic_retry=retry, reason=reason, evidence=evidence))
        if file_stamp(path) != before:
            raise RuntimeError(f'{path.name} changed during audit; rerun the audit.')
    target = DATASET / 'source_coverage_gaps_2018-202607.csv'
    import io
    stream = io.StringIO()
    fields = ['source', 'start', 'end_exclusive', 'missing_5min_timestamps', 'status', 'automatic_retry', 'reason', 'evidence']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(target, stream.getvalue())
    atomic_text(target.with_suffix('.json'), json.dumps({
        'checked_at': pd.Timestamp.now(tz='UTC').isoformat(),
        'start': start, 'end_exclusive': end, 'sources': stamps,
        'scope': 'Five-minute timestamp coverage, not a claim that every column is populated.',
        'notes': str(NOTES_PATH), 'downloads': 0,
    }, indent=2)+'\n')
    return target
