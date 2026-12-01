from __future__ import annotations

from dataclasses import dataclass
import csv
import io
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PERCENTILE_LEVELS = np.array([.01, .05, .1, .25, .5, .75, .9, .95, .99])
FAN_LEVELS = np.r_[0., PERCENTILE_LEVELS, 1.]
FAN_COLORS = ("#060E55", "#0952D8", "#19B18B", "#0CF5BA")

RESULTS_ROOT = (Path(__file__).resolve().parents[2] / '2_Optimizer' / 'optimizer'
                / '2_Optimizer' / 'Optimization_data')

def latest_detailed_source(root=RESULTS_ROOT):

    root = Path(root)
    pointers = [root / 'latest_run.json', *root.glob('configurations/*/latest_run.json')]
    pointers = sorted((p for p in pointers if p.is_file()),
                      key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for pointer in pointers:
        record = json.loads(pointer.read_text(encoding='utf-8'))
        if record.get('detailed_output_path'):
            path = Path(record['detailed_output_path'])
            if path.is_file():
                return path
    return root / 'optimization_results_detailed.csv'

DEFAULT_SOURCE = latest_detailed_source()

def scenario_columns(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}\nRun 1_optimize.ipynb to generate the detailed results first.')
    with path.open(newline='', encoding='utf-8') as stream:
        columns = next(csv.reader(stream), [])
    if not columns or columns[0] != 'interval_date' or len(set(columns)) != len(columns):
        raise ValueError('Expected interval_date followed by unique scenario columns.')
    designs = {}
    for column in columns[1:]:
        match = re.fullmatch(r'price=.+\|generation=.+\|bess=(\d+)', column)
        if match is None:
            raise ValueError(f'Unrecognised scenario column: {column}')
        designs.setdefault(int(match.group(1)), []).append(column)
    if not designs:
        raise ValueError('No scenario revenue columns found.')
    return dict(sorted(designs.items()))

def _fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino

def validate_energy_export(path):

    path = Path(path)
    metadata_path = path.with_suffix('.metadata.json')
    message = ('An energy-only detailed export is required. Rerun 1_optimize.ipynb with the updated exporter, '
               'then rerun this analysis. The previous detailed CSV contains net revenue.')
    if not metadata_path.is_file():
        raise ValueError(message)
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    stat = path.stat()
    if (metadata.get('revenue_metric') != 'energy_revenue'
            or metadata.get('csv_size_bytes') != stat.st_size
            or metadata.get('csv_mtime_ns') != stat.st_mtime_ns):
        raise ValueError(message)
    return metadata

def _parse(header, data, columns):
    frame = pd.read_csv(io.BytesIO(header + data), usecols=['interval_date', *columns],
                        dtype={column: 'float64' for column in columns})
    dates = pd.to_datetime(frame.pop('interval_date'), errors='raise')
    frame.index = pd.DatetimeIndex(dates, name='interval_date')
    frame = frame.loc[:, columns]
    if frame.empty or frame.index.hasnans or not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Detailed results contain empty, missing or non-finite values.')
    return frame

@dataclass
class HourlyScatter:
    png: bytes
    bess_design: int
    simulations: int
    hours: int
    points: int
    first_hour: pd.Timestamp
    last_hour: pd.Timestamp
    interval_minutes: int
    partial_hours: int
    minimum: float
    maximum: float
    displayed_points: int
    display_minimum: float
    display_maximum: float
    typical_year_png: bytes | None = None
    typical_day_png: bytes | None = None

def _stage_hourly(path, bess_design, staged_path, block_bytes, progress):

    designs = scenario_columns(path)
    if bess_design not in designs:
        raise ValueError(f'BESS_DESIGN={bess_design!r} is unavailable. Choose from {list(designs)}.')
    columns = designs[bess_design]
    fingerprint = _fingerprint(path)
    previous = cadence = pending = None
    first_hour = last_hour = None
    hours = partial_hours = 0
    lower, upper = np.inf, -np.inf
    from matplotlib.dates import date2num

    with staged_path.open('wb') as staged, path.open('rb') as stream:
        header = stream.readline()

        def write_hours(frame):
            nonlocal hours, first_hour, last_hour, lower, upper, partial_hours
            if frame.empty:
                return
            keys = frame.index.floor('h')
            totals = frame.groupby(keys).sum()
            counts = frame.groupby(keys).size()
            expected = int(pd.Timedelta(hours=1) / cadence) if cadence is not None else 1
            partial_hours += int((counts != expected).sum())
            values = totals.to_numpy()
            if not np.isfinite(values).all():
                raise ValueError('Hourly revenue sums contain non-finite values.')
            np.column_stack([date2num(totals.index.to_numpy()), values]).astype('<f8').tofile(staged)
            hours += len(totals)
            first_hour = totals.index[0] if first_hour is None else first_hour
            last_hour = totals.index[-1]
            lower, upper = min(lower, float(values.min())), max(upper, float(values.max()))

        if progress:
            progress('Reading hourly revenue', 0, fingerprint[0])
        while True:
            lines = stream.readlines(block_bytes)
            if not lines:
                break
            frame = _parse(header, b''.join(lines), columns)
            dates = frame.index
            if dates.tz is not None:
                raise ValueError('Expected timezone-naive optimizer timestamps.')
            deltas = dates.to_series().diff().iloc[1:]
            if previous is not None:
                deltas = pd.concat([pd.Series([dates[0] - previous]), deltas], ignore_index=True)
            if cadence is None and len(deltas):
                cadence = deltas.iloc[0]
                minutes = cadence / pd.Timedelta(minutes=1)
                if minutes < 1 or not float(minutes).is_integer() or 60 % minutes:
                    raise ValueError('Input resolution must be a positive whole-minute divisor of an hour.')
            if (not dates.is_monotonic_increasing or not dates.is_unique
                    or (cadence is not None and not (deltas == cadence).all())):
                raise ValueError('Detailed results must have consecutive, unique intervals at a consistent resolution.')
            if cadence is not None and (dates != dates.floor(f'{int(cadence / pd.Timedelta(minutes=1))}min')).any():
                raise ValueError('Interval timestamps must align with the hour for hourly revenue totals.')
            previous = dates[-1]
            if pending is not None:
                frame = pd.concat([pending, frame])
            last_key = frame.index[-1].floor('h')
            write_hours(frame.loc[frame.index.floor('h') != last_key])
            pending = frame.loc[frame.index.floor('h') == last_key].copy()
            if progress:
                progress('Reading hourly revenue', stream.tell(), fingerprint[0])
        if pending is None:
            raise ValueError('Detailed results have a header but no interval rows.')
        write_hours(pending)
    if _fingerprint(path) != fingerprint:
        raise ValueError('Detailed results changed while reading. Rerun after optimization finishes.')
    return dict(bess_design=bess_design, simulations=len(columns), hours=hours,
                points=hours * len(columns), first_hour=first_hour, last_hour=last_hour,
                interval_minutes=int(cadence / pd.Timedelta(minutes=1)) if cadence is not None else 60,
                partial_hours=partial_hours, minimum=lower, maximum=upper)

def _weekly_percentiles(staged_path, stats, progress, y_max=None):

    from matplotlib.dates import date2num
    raw = np.memmap(staged_path, mode='r', dtype='<f8',
                    shape=(stats['hours'], stats['simulations'] + 1))
    first_week = stats['first_hour'].normalize() - pd.Timedelta(days=stats['first_hour'].weekday())
    last_week = stats['last_hour'].normalize() - pd.Timedelta(days=stats['last_hour'].weekday())
    week_boundaries = pd.date_range(first_week, last_week + pd.Timedelta(days=7), freq='7D')
    quantiles, displayed_quantiles, stops, edges = [], [], [], []
    displayed = 0
    try:
        for i, (week_start, week_stop) in enumerate(zip(week_boundaries[:-1], week_boundaries[1:])):
            start, stop = np.searchsorted(raw[:, 0], date2num([week_start, week_stop]))
            if start == stop:
                continue
            values = raw[start:stop, 1:].copy(order='C')
            bounds = np.quantile(values, PERCENTILE_LEVELS, overwrite_input=True)
            visible = (values >= bounds[0]) & (values <= bounds[-1])
            if y_max is not None:
                visible &= values <= y_max
            displayed += int(visible.sum())
            shown = values[visible]
            displayed_quantiles.append(np.quantile(shown, FAN_LEVELS) if shown.size
                                       else np.full(len(FAN_LEVELS), np.nan))
            del values
            quantiles.append(bounds)
            stops.append(stop)
            edges.append(float(raw[start, 0]))
            if progress:
                progress('Applying existing weekly point selection', i + 1, len(week_boundaries) - 1)
        edges.append(float(raw[-1, 0]) + 1 / 24)
    finally:
        raw._mmap.close()
    quantiles = np.asarray(quantiles)
    stats.update(displayed_points=displayed, display_minimum=float(quantiles[:, 0].min()),
                 display_maximum=float(quantiles[:, -1].max()))
    if not displayed:
        raise ValueError('No hourly observations remain within the percentile and y-axis limits.')
    return quantiles, np.asarray(stops), np.asarray(edges), np.asarray(displayed_quantiles)

def _visible_observations(values, rows, weekly_quantiles, week_stops, y_max):
    weeks = np.searchsorted(week_stops, rows, side='right')
    bounds = weekly_quantiles[weeks]
    visible = (values >= bounds[:, :1]) & (values <= bounds[:, -1:])
    if y_max is not None:
        visible &= values <= y_max
    return visible

def _shown_group_quantiles(raw, rows, weekly_quantiles, week_stops, y_max):
    values = raw[rows, 1:]
    visible = _visible_observations(values, rows, weekly_quantiles, week_stops, y_max)
    shown = values[visible]
    return (np.quantile(shown, FAN_LEVELS, overwrite_input=True) if shown.size
            else np.full(len(FAN_LEVELS), np.nan))

def _row_quantiles(values):

    ordered = np.sort(values, axis=1)
    counts = np.isfinite(ordered).sum(axis=1)
    positions = np.maximum(counts - 1, 0)[:, None] * FAN_LEVELS
    lower = positions.astype(int)
    upper = np.ceil(positions).astype(int)
    left = np.take_along_axis(ordered, lower, axis=1)
    right = np.take_along_axis(ordered, upper, axis=1)
    return left + (right - left) * (positions - lower)

def _hourly_percentiles(staged_path, stats, progress, weekly_quantiles, week_stops, y_max):

    raw = np.memmap(staged_path, mode='r', dtype='<f8',
                    shape=(stats['hours'], stats['simulations'] + 1))
    quantiles = np.full((stats['hours'], len(FAN_LEVELS)), np.nan)
    rows_per_chunk = max(1, 250_000 // stats['simulations'])
    try:
        edges = np.r_[raw[:, 0], raw[-1, 0] + 1 / 24]
        for start in range(0, stats['hours'], rows_per_chunk):
            stop = min(start + rows_per_chunk, stats['hours'])
            values = raw[start:stop, 1:].copy()
            visible = _visible_observations(values, np.arange(start, stop), weekly_quantiles, week_stops, y_max)
            values[~visible] = np.nan
            quantiles[start:stop] = _row_quantiles(values)
            if progress:
                progress('Calculating chronological hourly bands', stop, stats['hours'])
    finally:
        raw._mmap.close()
    return quantiles, edges

def _jitter_within_groups(dates, edges, groups, amount, simulations, rng):

    left = np.maximum(dates - amount, edges[groups])
    right = np.minimum(dates + amount, np.nextafter(edges[groups + 1], -np.inf))
    return rng.uniform(np.repeat(left, simulations), np.repeat(right, simulations))

def _typical_year_dates(dates):

    from matplotlib.dates import date2num
    dates = pd.DatetimeIndex(dates)
    return date2num(pd.to_datetime(dict(year=np.full(len(dates), 2000),
                                       month=dates.month, day=dates.day, hour=dates.hour)))

def _typical_year_percentiles(staged_path, stats, progress, weekly_quantiles, week_stops, y_max):

    from matplotlib.dates import date2num
    dates = pd.date_range(stats['first_hour'], periods=stats['hours'], freq='h')
    seasonal_dates = _typical_year_dates(dates)
    first, last = date2num([pd.Timestamp('2000-01-01'), pd.Timestamp('2001-01-01')])
    bins = np.rint((seasonal_dates - first) * 24).astype(int)
    edges = first + np.arange(int((last - first) * 24) + 1) / 24
    seasonal_dates = edges[bins]
    order = np.argsort(bins, kind='stable')
    stops = np.searchsorted(bins[order], np.arange(len(edges)), side='left')
    quantiles = np.full((len(edges) - 1, len(FAN_LEVELS)), np.nan)
    raw = np.memmap(staged_path, mode='r', dtype='<f8',
                    shape=(stats['hours'], stats['simulations'] + 1))
    try:
        for i in range(len(quantiles)):
            rows = order[stops[i]:stops[i + 1]]
            quantiles[i] = _shown_group_quantiles(raw, rows, weekly_quantiles, week_stops, y_max)
            if progress:
                progress('Calculating typical-year hourly bands', i + 1, len(quantiles))
    finally:
        raw._mmap.close()
    return seasonal_dates, quantiles, edges

def _typical_day_percentiles(staged_path, stats, progress, weekly_quantiles, week_stops, y_max):

    hours = pd.date_range(stats['first_hour'], periods=stats['hours'], freq='h').hour.to_numpy()
    quantiles = np.full((24, len(FAN_LEVELS)), np.nan)
    raw = np.memmap(staged_path, mode='r', dtype='<f8',
                    shape=(stats['hours'], stats['simulations'] + 1))
    try:
        for hour in range(24):
            rows = np.flatnonzero(hours == hour)
            quantiles[hour] = _shown_group_quantiles(raw, rows, weekly_quantiles, week_stops, y_max)
            if progress:
                progress('Calculating typical-day hourly bands', hour + 1, 24)
    finally:
        raw._mmap.close()

    return hours, np.vstack([quantiles, quantiles[:1]]), np.arange(26) - .5

def _fan_segments(edges, quantiles, period=None, stepped=False):

    centres = (edges[:-1] + edges[1:]) / 2
    valid = np.isfinite(quantiles).all(axis=1)
    if stepped:
        indices = np.flatnonzero(valid)
        if not len(indices):
            return []

        return [(np.repeat(edges[run[0]:run[-1] + 2], 2)[1:-1],
                 np.repeat(quantiles[run], 2, axis=0))
                for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)]

    def segment(base_x, base_values, boundaries, boundary_min, boundary_max):
        x = np.unique(np.r_[base_x, boundaries])
        values = np.column_stack([np.interp(x, base_x, base_values[:, i])
                                  for i in range(quantiles.shape[1])])
        positions = np.searchsorted(x, boundaries)
        values[positions, 0] = boundary_min
        values[positions, -1] = boundary_max
        return x, values

    if period is not None and valid.all():
        base_x = np.r_[centres[-1] - period, centres, centres[0] + period]
        base_values = np.vstack([quantiles[-1], quantiles, quantiles[0]])
        left = np.r_[quantiles[-1, 0], quantiles[:, 0]]
        right = np.r_[quantiles[:, 0], quantiles[0, 0]]
        lower = np.minimum(left, right)
        left = np.r_[quantiles[-1, -1], quantiles[:, -1]]
        right = np.r_[quantiles[:, -1], quantiles[0, -1]]
        upper = np.maximum(left, right)
        return [segment(base_x, base_values, edges, lower, upper)]
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    segments = []
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        start, stop = run[0], run[-1]
        base_x = np.r_[edges[start], centres[run], edges[stop + 1]]
        base_values = np.vstack([quantiles[start], quantiles[run], quantiles[stop]])
        lower = np.r_[quantiles[start, 0],
                      np.minimum(quantiles[run[:-1], 0], quantiles[run[1:], 0]), quantiles[stop, 0]]
        upper = np.r_[quantiles[start, -1],
                      np.maximum(quantiles[run[:-1], -1], quantiles[run[1:], -1]), quantiles[stop, -1]]
        segments.append(segment(base_x, base_values, edges[start:stop + 2], lower, upper))
    return segments

def _pixel_column_limits(x, bounds, pixel_edges):

    columns = np.flatnonzero((pixel_edges[1:] >= x[0]) & (pixel_edges[:-1] <= x[-1]))
    centres = (pixel_edges[columns] + pixel_edges[columns + 1]) / 2
    limits = np.column_stack([np.interp(centres, x, bounds[:, i]) for i in range(len(FAN_LEVELS))])
    left = np.maximum(pixel_edges[columns], x[0])
    right = np.minimum(pixel_edges[columns + 1], x[-1])
    lower = np.minimum(np.interp(left, x, bounds[:, 0]), np.interp(right, x, bounds[:, 0]))
    upper = np.maximum(np.interp(left, x, bounds[:, -1]), np.interp(right, x, bounds[:, -1]))
    starts, stops = np.searchsorted(x, left), np.searchsorted(x, right, side='right')
    for i, (start, stop) in enumerate(zip(starts, stops)):
        if stop > start:
            lower[i] = min(lower[i], bounds[start:stop, 0].min())
            upper[i] = max(upper[i], bounds[start:stop, -1].max())
    limits[:, 0], limits[:, -1] = lower, upper
    return columns, limits

def _draw_percentile_gradient(axis, edges, quantiles, renderer, color_map, norm, period=None, opacity=.85, stepped=False):

    segments = _fan_segments(edges, quantiles, period, stepped=stepped)
    width, height = max(1, int(np.ceil(axis.bbox.width))), max(1, int(np.ceil(axis.bbox.height)))
    pixel_x_edges = axis.bbox.x0 + np.arange(width + 1) * axis.bbox.width / width
    pixel_y = axis.bbox.y0 + (np.arange(height) + .5) * axis.bbox.height / height
    inverse = axis.transData.inverted()
    x_edges = inverse.transform(np.column_stack([pixel_x_edges, np.full(width + 1, axis.bbox.y0)]))[:, 0]
    pixel_y_edges = axis.bbox.y0 + np.arange(height + 1) * axis.bbox.height / height
    y_edges = inverse.transform(np.column_stack([np.full(height + 1, axis.bbox.x0), pixel_y_edges]))[:, 1]
    y_values = inverse.transform(np.column_stack([np.full(height, axis.bbox.x0), pixel_y]))[:, 1]
    rgba = np.zeros((height, width, 4))
    for x, bounds in segments:
        columns, interpolated = _pixel_column_limits(x, bounds, x_edges)
        for column, limits in zip(columns, interpolated):
            visible = (y_edges[1:] >= limits[0]) & (y_edges[:-1] <= limits[-1])
            if not visible.any():
                continue
            positions = (np.full(int(visible.sum()), .5) if limits[0] == limits[-1]
                         else np.interp(y_values[visible], limits, FAN_LEVELS))
            rgba[visible, column] = color_map(norm(positions))
            rgba[visible, column, 3] = opacity
    shading = axis.imshow(rgba, origin='lower', extent=(0, 1, 0, 1),
                          transform=axis.transAxes, interpolation='nearest',
                          aspect='auto', zorder=10)
    shading.draw(renderer)
    shading.remove()
    return segments

def _percentile_positions(values, bounds):

    indices = np.clip((values[:, None] >= bounds).sum(axis=1) - 1, 0, len(FAN_LEVELS) - 2)
    rows = np.arange(len(values))
    low, high = bounds[rows, indices], bounds[rows, indices + 1]
    fraction = np.divide(values - low, high - low, out=np.zeros_like(values), where=high > low)
    fraction = np.clip(fraction, 0, 1)
    result = FAN_LEVELS[indices] + fraction * (FAN_LEVELS[indices + 1] - FAN_LEVELS[indices])
    result[values < bounds[:, 0]] = 0.
    result[values >= bounds[:, -1]] = 1.
    result[(bounds[:, 0] == bounds[:, -1]) & (values == bounds[:, 0])] = .5
    return result

def plot_hourly_revenue(path=DEFAULT_SOURCE, bess_design=0, *, block_bytes=8 * 1024 ** 2,
                        render_chunk_points=250_000, dot_size=4, jitter_hours=.3,
                        random_seed=0, y_max=None, progress=None, include_typical_year=False,
                        include_typical_day=False, daily_jitter_hours=.3,
                        gradient_opacity=.85, dot_opacity=.1, y_scale='linear', y_linear_width=100):

    if y_scale not in ('linear', 'asinh'):
        raise ValueError('Y scale must be linear or asinh.')
    if not np.isfinite(y_linear_width) or y_linear_width <= 0:
        raise ValueError('Y linear width must be positive and finite.')
    if any(not np.isfinite(value) or not 0 < value <= 1 for value in (gradient_opacity, dot_opacity)):
        raise ValueError('Gradient and dot opacity must be greater than 0 and at most 1.')
    if block_bytes < 1 or render_chunk_points < 1:
        raise ValueError('Chunk sizes must be positive.')
    if not np.isfinite(dot_size) or dot_size <= 0 or not np.isfinite(jitter_hours) or jitter_hours < 0:
        raise ValueError('Dot size must be positive and jitter hours must be non-negative and finite.')
    if not np.isfinite(daily_jitter_hours) or not 0 <= daily_jitter_hours < .5:
        raise ValueError('Daily jitter hours must be between 0 and 0.5 (exclusive).')
    if y_max is not None and not np.isfinite(y_max):
        raise ValueError('Y-axis maximum must be finite or None.')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import dates as mdates
    from matplotlib.ticker import FuncFormatter, MaxNLocator, AsinhLocator
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from PIL import Image

    path = Path(path).resolve()
    validate_energy_export(path)
    with TemporaryDirectory(prefix='revenue-hourly-') as temporary:
        staged_path = Path(temporary) / 'hourly.bin'
        stats = _stage_hourly(path, bess_design, staged_path, block_bytes, progress)
        weekly_quantiles, week_stops, _, _ = _weekly_percentiles(staged_path, stats, progress, y_max)
        chronological_quantiles, hourly_edges = _hourly_percentiles(
            staged_path, stats, progress, weekly_quantiles, week_stops, y_max)
        images = {}
        if include_typical_year:
            seasonal_dates, seasonal_quantiles, seasonal_edges = _typical_year_percentiles(staged_path, stats, progress, weekly_quantiles, week_stops, y_max)
        if include_typical_day:
            daily_hours, daily_quantiles, daily_edges = _typical_day_percentiles(staged_path, stats, progress, weekly_quantiles, week_stops, y_max)
        views = ['history'] + (['year'] if include_typical_year else []) + (['day'] if include_typical_day else [])
        for view in views:
            typical_year, typical_day = view == 'year', view == 'day'
            rng = np.random.default_rng(random_seed)
            band_quantiles = seasonal_quantiles if typical_year else chronological_quantiles
            band_edges = seasonal_edges.copy() if typical_year else hourly_edges.copy()
            if typical_day:
                band_quantiles, band_edges = daily_quantiles, daily_edges
            figure = Figure(figsize=(15, 6), dpi=150)
            canvas = FigureCanvasAgg(figure)
            axis = figure.add_subplot(111)
            figure.subplots_adjust(left=.09, right=.94, bottom=.11, top=.79)
            period = 'Typical year' if typical_year else f"{stats['first_hour'].year}–{stats['last_hour'].year}"
            if typical_day:
                period = 'Typical day'
            axis.set_title(f"{period} hourly energy revenue · BESS design {bess_design} · Min–max envelope", pad=50)
            color_map = LinearSegmentedColormap.from_list('fan', FAN_COLORS, N=1024)
            norm = Normalize(0, 1)
            reference_lines = ((.99, '#4b5563', ':', .9, 'P99'),
                               (.95, '#FF5E00', '--', .8, 'P95'),
                               (.5, '#00DAA4', '-', 1.2, 'P50'),
                               (.05, '#FF5E00', '--', .8, 'P5'),
                               (.01, '#4b5563', ':', .9, 'P1'))
            axis.legend(handles=[Line2D([], [], color=color, linestyle=style, linewidth=width, label=label)
                                 for _, color, style, width, label in reference_lines],
                        loc='lower right', bbox_to_anchor=(1, 1.005), ncol=5, frameon=False,
                        title=('Hourly distribution across all dates' if typical_day else
                               'Calendar-hour distribution across years' if typical_year else 'Hourly distribution across simulations'))
            color_bar = figure.colorbar(ScalarMappable(norm=norm, cmap=color_map), ax=axis,
                                       ticks=[0, .05, .25, .5, .75, .95, 1], fraction=.025, pad=.025)
            color_bar.ax.set_yticklabels(['Min', 'P5', 'P25', 'P50', 'P75', 'P95', 'Max'])
            color_bar.set_label('Percentile of displayed dots')
            jitter_label = ' · jitter within each hour' if jitter_hours else ''
            axis.set_xlabel(('Month' if typical_year else 'Date / time') + jitter_label)
            axis.set_ylabel('Hourly energy revenue ($/hour)' +
                            ('\nCompressed scale · linear near $0' if y_scale == 'asinh' else ''))
            axis.xaxis_date()
            locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
            axis.xaxis.set_major_locator(locator)
            axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            first, last = mdates.date2num([stats['first_hour'], stats['last_hour']])
            axis.set_xlim(hourly_edges[0], hourly_edges[-1])
            if typical_year:
                axis.set_xlim(seasonal_edges[0], seasonal_edges[-1])
                axis.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=15))
                axis.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
            if typical_day:
                jitter_label = f' · horizontal jitter ±{daily_jitter_hours * 60:g} minutes' if daily_jitter_hours else ''
                axis.set_xlabel('Time of day' + jitter_label)
                axis.set_xlim(0, 24)
                axis.set_xticks(np.arange(0, 25, 2))
                axis.set_xticklabels([f'{hour:02d}:00' for hour in range(0, 25, 2)])
            low, high = stats['display_minimum'], stats['display_maximum']
            if y_max is not None:
                if y_max <= low:
                    raise ValueError('Y-axis maximum must be above the lower percentile bound.')
                high = y_max
            def currency_tick(value, position):
                if value == 0:
                    return '$0'
                sign = '−' if value < 0 else ''
                scale, suffix = next(((scale, suffix) for scale, suffix in
                    ((1e9, 'B'), (1e6, 'M'), (1e3, 'k')) if abs(value) >= scale), (1, ''))
                return f'{sign}${abs(value) / scale:,.6g}{suffix}'
            if y_scale == 'asinh':
                axis.set_yscale('asinh', linear_width=y_linear_width)
            axis.yaxis.set_major_formatter(FuncFormatter(currency_tick))
            if y_scale == 'asinh':
                axis.yaxis.set_major_locator(AsinhLocator(linear_width=y_linear_width, numticks=10, base=10, subs=(1,)))
                axis.minorticks_off()
            else:
                axis.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
            pad = max(abs(low) * .001, .01) if low == high else 0
            axis.set_ylim(low - pad, high + pad)
            axis.grid(alpha=.15, linewidth=.5)
            canvas.draw()
            renderer = canvas.get_renderer()
            width = stats['simulations'] + 1
            rows_per_chunk = max(1, render_chunk_points // stats['simulations'])
            drawn = processed = 0
            phase = 'Drawing typical-year dots within P1–P99' if typical_year else 'Drawing dots within P1–P99'
            if typical_day:
                phase = 'Drawing typical-day dots within P1–P99'
            if progress:
                progress(phase, 0, stats['points'])
            with staged_path.open('rb') as staged:
                while True:
                    values = np.fromfile(staged, dtype='<f8', count=rows_per_chunk * width)
                    if not len(values):
                        break
                    values = values.reshape(-1, width)
                    first_row = processed // stats['simulations']
                    rows = np.arange(first_row, first_row + len(values))
                    dates = seasonal_dates[first_row:first_row + len(values)] if typical_year else values[:, 0]
                    if typical_day:
                        dates = daily_hours[first_row:first_row + len(values)].astype(float)
                    groups = np.searchsorted(band_edges, dates, side='right') - 1
                    jitter = daily_jitter_hours if typical_day else jitter_hours / 24
                    x = _jitter_within_groups(dates, band_edges, groups, jitter, stats['simulations'], rng)
                    if typical_day:
                        x %= 24
                    y = values[:, 1:].reshape(-1)
                    visible = _visible_observations(values[:, 1:], rows, weekly_quantiles, week_stops, y_max).reshape(-1)

                    group_bounds = np.repeat(band_quantiles[groups], stats['simulations'], axis=0)[visible]
                    processed += len(y)
                    x, y = x[visible], y[visible]
                    colors = color_map(norm(_percentile_positions(y, group_bounds)))
                    dots = axis.scatter(x, y, s=dot_size, c=colors, alpha=dot_opacity,
                                        linewidths=0, edgecolors='none', clip_on=True)
                    dots.draw(renderer)
                    dots.remove()
                    drawn += len(y)
                    if progress:
                        progress(phase, processed, stats['points'])
            if drawn != stats['displayed_points'] or processed != stats['points']:
                raise ValueError('The plotted point count does not match the percentile-filtered data.')

            fan_segments = _draw_percentile_gradient(
                axis, band_edges, band_quantiles, renderer, color_map, norm,
                period=seasonal_edges[-1] - seasonal_edges[0] if typical_year else None,
                opacity=gradient_opacity, stepped=typical_day)

            reference_alpha = min(1., .2 * axis.bbox.width / max(1, len(band_quantiles)))
            for level, color, style, width, _ in reference_lines:
                index = int(np.flatnonzero(FAN_LEVELS == level)[0])
                for x, quantiles in fan_segments:
                    if typical_day:

                        line_x, line_y = x, quantiles[:, index]
                    else:

                        line_x = np.unique(np.r_[x, np.linspace(max(x[0], axis.get_xlim()[0]),
                            min(x[-1], axis.get_xlim()[1]), max(2, int(axis.bbox.width)))])
                        line_y = np.interp(line_x, x, quantiles[:, index])
                    line, = axis.plot(line_x, line_y,
                                      color=color, linestyle=style, linewidth=width, alpha=reference_alpha)
                    line.draw(renderer)
                    line.remove()
            png = io.BytesIO()

            Image.fromarray(np.asarray(canvas.buffer_rgba())).save(png, format='PNG')
            images[view] = png.getvalue()
        return HourlyScatter(png=images['history'], typical_year_png=images.get('year'),
                             typical_day_png=images.get('day'), **stats)
