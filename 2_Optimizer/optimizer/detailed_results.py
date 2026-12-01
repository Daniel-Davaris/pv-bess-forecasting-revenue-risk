from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import pandas as pd

class IntervalRevenueWriter:

    def __init__(self, path, interval_count):
        self.path = Path(path)
        self.partial = self.path.with_suffix('.partial')
        self.interval_count = interval_count
        self.written = 0

    def __enter__(self):
        self.stream = self.partial.open('wb')
        return self

    def add(self, start, retained):
        if start != self.written or start + len(retained) > self.interval_count:
            raise ValueError('Detailed revenue intervals are missing, duplicated or out of order.')

        values = retained['interval_energy_revenue'].round(4).to_numpy(dtype='<f8')
        if not np.isfinite(values).all():
            raise ValueError('Detailed revenue contains non-finite values.')
        values.tofile(self.stream)
        self.stream.flush()
        self.written += len(retained)

    def __exit__(self, exc_type, exc, tb):
        self.stream.close()
        if exc_type is None:
            if self.written != self.interval_count:
                raise ValueError(f'Detailed revenue has {self.written} of {self.interval_count} intervals.')
            self.partial.replace(self.path)

def export_detailed_csv(path, dates, scenario_paths, labels, progress=None, chunk_rows=None):

    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    if not len(dates) or not labels or len(labels) != len(scenario_paths):
        raise ValueError('Detailed output requires dates and one label per scenario.')
    if len(set(labels)) != len(labels) or 'interval_date' in labels:
        raise ValueError('Detailed scenario labels must be unique.')

    chunk_rows = chunk_rows or max(1, min(8192, 8 * 1024 ** 2 // (8 * len(labels))))
    try:
        with ExitStack() as stack:
            arrays = []
            for source in scenario_paths:
                if Path(source).stat().st_size != len(dates) * 8:
                    raise ValueError(f'Incomplete detailed scenario: {source}')
                array = np.memmap(source, mode='r', dtype='<f8', shape=(len(dates),))
                stack.callback(array._mmap.close)
                arrays.append(array)
            stream = stack.enter_context(temporary.open('w', encoding='utf-8', newline=''))
            for start in range(0, len(dates), chunk_rows):
                stop = min(start + chunk_rows, len(dates))
                frame = pd.DataFrame({label: array[start:stop] for label, array in zip(labels, arrays)})
                frame.insert(0, 'interval_date', dates.iloc[start:stop].to_numpy())
                frame.to_csv(stream, index=False, header=start == 0, float_format='%.4f')
                if progress is not None:
                    progress(stop, len(dates))
        temporary.replace(path)

        stat = path.stat()
        metadata = path.with_suffix('.metadata.json')
        metadata_temporary = metadata.with_suffix('.json.tmp')
        metadata_temporary.write_text(json.dumps({
            'schema_version': 1, 'revenue_metric': 'energy_revenue',
            'excluded_components': ['lgc_revenue', 'duos_charges'],
            'interval_count': len(dates), 'scenario_count': len(labels),
            'csv_size_bytes': stat.st_size, 'csv_mtime_ns': stat.st_mtime_ns,
        }, indent=2) + '\n', encoding='utf-8')
        metadata_temporary.replace(metadata)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
