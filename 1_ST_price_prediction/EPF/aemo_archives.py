from pathlib import Path
import csv
import io
import os
import re
import tempfile
import urllib.request
import urllib.parse
import urllib.error
import zipfile

import pandas as pd

from EPF.run_storage import file_lock
from EPF.source_cache import requested_months

ARCHIVE_CACHE = Path(__file__).resolve().parent / '1_Dataset/Pre_processing/repair_archives'
TABLES = {
    ('PREDISPATCH', 'PRICE'): ('PREDISPATCHPRICE', 'PRICE'),
    ('PREDISPATCH', 'REGIONSUM'): ('PREDISPATCHREGIONSUM', 'REGION_SOLUTION'),
    ('PREDISPATCH', 'INTERCONNECTORRES'): ('PREDISPATCHINTERCONNECTORRES', 'INTERCONNECTOR_SOLN'),
    ('PDPASA', 'REGIONSOLUTION'): ('PDPASA_REGIONSOLUTION', 'REGIONSOLUTION'),
}

def cached_archive(url, cache_dir=ARCHIVE_CACHE):

    path = Path(cache_dir) / urllib.parse.unquote(url.rsplit('/', 1)[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path.with_suffix('.lock')):
        if path.exists():
            with zipfile.ZipFile(path) as archive:
                if not archive.namelist():
                    raise ValueError(f'Empty cached archive: {path}')
            return path
        fd, tmp = tempfile.mkstemp(prefix=path.name, suffix='.download', dir=path.parent)
        try:
            print(f'Downloading missing archive: {path.name}', flush=True)
            request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with os.fdopen(fd, 'wb') as output, urllib.request.urlopen(request, timeout=300) as response:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            with zipfile.ZipFile(tmp) as archive:
                if not archive.namelist():
                    raise ValueError(f'Empty archive returned: {url}')
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return path

def archive_urls(month, key, full_predispatch=False):
    month = pd.Period(month, freq='M')
    folder = 'PREDISP_ALL_DATA' if full_predispatch else 'DATA'
    base = (f'https://nemweb.com.au/Data_Archive/Wholesale_Electricity/MMSDM/{month.year}/'
            f'MMSDM_{month.year}_{month.month:02d}/MMSDM_Historical_Data_SQLLoader/{folder}/')
    request = urllib.request.Request(base, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=60) as response:
        html = response.read().decode('utf-8', errors='replace')
    pattern = re.compile(r'(?:^|_|%23|#)' + re.escape(key) + (r'(%23ALL%23|[0-9]*_[0-9])' if full_predispatch else r'(%23|(?:_D)?[0-9]*_[0-9])'), re.I)
    urls = [urllib.parse.urljoin(base, href) for href in re.findall(r'href=["\']([^"\']+)["\']', html, re.I)
            if href.lower().endswith('.zip') and pattern.search(href)]
    if not urls:
        raise RuntimeError(f'MMSDM archive: no file for {key!r} in {month}')
    return sorted(urls)

def native_rows(path, source, table):

    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.upper().endswith('.CSV'):
                continue
            headers = None
            with archive.open(name) as binary:
                for row in csv.reader(io.TextIOWrapper(binary, encoding='utf-8-sig')):
                    if len(row) < 5 or row[1].upper() != source or row[2].upper() not in ({table, 'REGION_PRICES', 'PRICE', 'REGION_PRICES_D'} if table == 'PRICE' else {table, table + '_D'}):
                        continue
                    if row[0] == 'I':
                        headers = [s.upper() for s in row[4:]]
                    elif row[0] == 'D' and headers:
                        yield dict(zip(headers, row[4:]))

def forecast_rows(forecast_type, table, value_cols, run_col, interval_col, entity_col,
                  start, end, cache_dir=ARCHIVE_CACHE, required_start=None):

    kind = forecast_type.upper()
    key, native_table = TABLES[(kind, table.upper())]
    native_run = 'LASTCHANGED' if kind == 'PREDISPATCH' else 'RUN_DATETIME'
    native_interval = 'DATETIME' if kind == 'PREDISPATCH' else 'INTERVAL_DATETIME'
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    lower, upper = start.strftime('%Y/%m/%d %H:%M:%S'), end.strftime('%Y/%m/%d %H:%M:%S')
    rows = []
    for month in requested_months(start, end):
        try:
            try:
                urls = archive_urls(month, key, kind == 'PREDISPATCH')
            except (RuntimeError, urllib.error.HTTPError):
                if kind != 'PREDISPATCH':
                    raise
                urls = archive_urls(month, key, False)
        except RuntimeError as error:
            if (required_start is not None and month < pd.Timestamp(required_start).to_period('M')
                    and 'MMSDM archive: no file for ' in str(error)):
                print(f'Prior-month context unavailable for {key} in {month}; '
                      'any resulting gaps will remain missing.', flush=True)
                continue
            raise
        for url in urls:
            path = cached_archive(url, cache_dir)
            for row in native_rows(path, kind, native_table):
                if row.get('INTERVENTION', '0') not in ('', '0'):
                    continue
                stamp = row[native_run]
                if not lower <= stamp <= upper:
                    continue
                item = {run_col: stamp, interval_col: row[native_interval], entity_col: row[entity_col],
                        '__published_at': row.get('LASTCHANGED', stamp),
                        '__run_id': row.get('PREDISPATCHSEQNO', stamp),
                        '__run_type': row.get('RUNTYPE', 'OUTAGE_LRC')}
                item.update({column: row[column] for column in value_cols})
                rows.append(item)
    if not rows:
        raise ValueError(f'No native forecast records for {key} from {start} to {end}')
    frame = pd.DataFrame(rows)
    nominal = pd.to_datetime(frame[run_col], format='mixed')
    published = pd.to_datetime(frame['__published_at'], format='mixed')
    if kind == 'PREDISPATCH':

        frame[run_col] = published.groupby(frame['__run_id']).transform('max')
    else:
        frame[run_col] = nominal.where(nominal >= published, published)
        frame['_nominal_run'] = nominal
        frame['_scenario_priority'] = frame['__run_type'].eq('LOR').astype('int8')
    return frame.drop(columns=['__published_at', '__run_id', '__run_type']).drop_duplicates()
