from pathlib import Path
import logging
import math
import os
import subprocess
import tempfile
import textwrap
import traceback
import zipfile
import urllib.request
import urllib.error
from EPF.runtime import nemseer_python, subprocess_environment
from EPF.progress import tqdm
import nemosis
import pandas as pd
import io
import openpyxl
import pyarrow as pa
import pyarrow.parquet as pq

logging.getLogger("nemosis").setLevel(logging.WARNING)

"""
A generic scheduler function to fetch datasource data by months
and skip re pulling existing months
"""

def _month_compiler_locked(
        datasource_fetch_function: callable,
        start_date:pd.Timestamp,
        end_date:pd.Timestamp,
        datasource_file_path:Path,
        fallback_fetch_function: callable = None,
        cache_dir: Path = Path("Pre_processing/temporary_cache"),
        retry_known_gaps: bool = False,
        ):

    from EPF.source_cache import cached_index, covers, requested_months, preserve_merge, atomic_parquet, merge_month_parts
    from EPF.source_cache import load_month_receipts, save_month_receipt, checked_month, archive_definitively_missing, legacy_month_attempts
    datasource_file_path = Path(datasource_file_path)
    start_date, end_date = pd.Timestamp(start_date), pd.Timestamp(end_date)
    months = requested_months(start_date, end_date)
    parts_dir = datasource_file_path.parent / f"{datasource_file_path.stem}_parts"

    stored = cached_index(datasource_file_path, months[0].start_time, (months[-1]+1).start_time)
    from EPF.source_availability import confirmed_missing_ranges
    unavailable = confirmed_missing_ranges(datasource_file_path, start_date, end_date,
                                           retry_known_gaps=retry_known_gaps)
    if covers(stored, start_date, end_date, allow_month_boundary=True, unavailable_ranges=unavailable):
        print(f"{datasource_file_path.name}: coverage check passed (known exclusions respected); no download or rewrite.", flush=True)
        return datasource_file_path

    part_files = {}
    part_indices = {}
    for month in months:
        part = parts_dir / f"{month}.parquet"
        if part.exists():
            part_indices[str(month)] = cached_index(part)
            part_files[str(month)] = part

    receipts = load_month_receipts(datasource_file_path)

    from EPF.runtime import ROOT
    legacy = {}
    if (not retry_known_gaps and
            datasource_file_path.resolve().parent == ROOT / 'EPF/1_Dataset/Processed_data' and
            any(str(month) not in receipts for month in months)):
        legacy = legacy_month_attempts(datasource_file_path,
            (ROOT / 'runs').glob('*/logs/*/EPF__1_Dataset__run_datasources.ipynb.log'))
    for month in months:
        key = str(month)
        if key in receipts or retry_known_gaps:
            continue
        index = stored.union(part_indices.get(key, pd.DatetimeIndex([])))
        if key in part_files:

            save_month_receipt(datasource_file_path, receipts, month, index,
                               evidence=f'completed monthly part: {part_files[key]}')
        elif key in legacy:
            status, evidence = legacy[key]
            if status == 'unavailable' or len(index[(index >= month.start_time) & (index < (month+1).start_time)]):
                save_month_receipt(datasource_file_path, receipts, month, index, status, evidence)

    datasource_file_year_month_range = set()
    known_gap_months = set()
    for month in months:
        index = stored.union(part_indices.get(str(month), pd.DatetimeIndex([])))
        lo, hi = max(start_date, month.start_time), min(end_date, (month+1).start_time)
        if covers(index, lo, hi, allow_month_boundary=True, unavailable_ranges=unavailable):
            datasource_file_year_month_range.add(month)
        elif not retry_known_gaps and checked_month(receipts.get(str(month)), month, index,
                datasource_file_path.exists() or str(month) in part_files):
            datasource_file_year_month_range.add(month)
            known_gap_months.add(month)
    datasource_required_total_range = months.to_timestamp()

    for i, month in enumerate(tqdm(datasource_required_total_range, desc=datasource_file_path.stem, unit='month')):

        if month.to_period("M") in datasource_file_year_month_range:
            reason = ('previously checked; cached gaps remain (not proof of upstream unavailability); '
                      'RETRY_KNOWN_SOURCE_GAPS=True to retry' if month.to_period('M') in known_gap_months
                      else 'already processed')
            print(f"{i + 1:3d}/{len(datasource_required_total_range)} {month:%Y-%m} skipping ({reason}).", flush=True)
            continue

        else:

            current_month_start = month.strftime("%Y/%m/%d %H:%M:%S")

            current_month_end = (month + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).strftime("%Y/%m/%d %H:%M:%S")

            print(f"{i + 1:3d}/{len(datasource_required_total_range)} {month:%Y-%m} fetching...", flush=True)

            def remember_missing_archive(error):
                if archive_definitively_missing(error):
                    index = stored.union(part_indices.get(f'{month:%Y-%m}', pd.DatetimeIndex([])))
                    save_month_receipt(datasource_file_path, receipts, month.to_period('M'),
                                       index, 'unavailable', str(error))

            try:
                datasource_data = datasource_fetch_function(current_month_start, current_month_end)
            except nemosis.custom_errors.NoDataToReturn:

                if fallback_fetch_function is not None:
                    print(f"  {month:%Y-%m} nemosis found no data — trying archive fallback...", flush=True)
                    try:
                        datasource_data = fallback_fetch_function(current_month_start, current_month_end)
                        print(f"  {month:%Y-%m} fallback succeeded.", flush=True)
                    except Exception as backup_err:
                        remember_missing_archive(backup_err)
                        print(f"  {month:%Y-%m} SKIPPED — fallback also failed: {backup_err}", flush=True)
                        continue
                else:
                    print(f"  {month:%Y-%m} SKIPPED — no data available from AEMO (nemosis NoDataToReturn).", flush=True)
                    continue
            except RuntimeError as e:
                if "404" in str(e) or "not available from MMS Historical Data SQL Loader" in str(e):
                    if fallback_fetch_function is not None:
                        print(f"  {month:%Y-%m} primary 404 — falling back to per-run archive...", flush=True)
                        try:
                            datasource_data = fallback_fetch_function(current_month_start, current_month_end)
                            print(f"  {month:%Y-%m} backup succeeded.", flush=True)
                        except Exception as backup_err:
                            remember_missing_archive(backup_err)
                            print(f"  {month:%Y-%m} SKIPPED — backup also failed: {backup_err}", flush=True)
                            continue
                    else:
                        print(f"  {month:%Y-%m} SKIPPED — 404 Not Found (file unavailable on AEMO server).", flush=True)
                        continue
                else:
                    raise

            def _rows_in_month(data):
                if data is None or data.empty:
                    return 0
                try:
                    idx = pd.to_datetime(data.index)
                    return int(((idx >= pd.Timestamp(current_month_start)) &
                                (idx < pd.Timestamp(current_month_end))).sum())
                except Exception:
                    return len(data)

            if _rows_in_month(datasource_data) == 0 and fallback_fetch_function is not None:
                print(f"  {month:%Y-%m} primary returned no rows for this month — trying archive fallback...", flush=True)
                try:
                    datasource_data = fallback_fetch_function(current_month_start, current_month_end)
                    print(f"  {month:%Y-%m} fallback succeeded.", flush=True)
                except Exception as backup_err:
                    remember_missing_archive(backup_err)
                    print(f"  {month:%Y-%m} SKIPPED — fallback also failed: {backup_err}", flush=True)
                    continue

            if _rows_in_month(datasource_data) == 0:
                print(f"  {month:%Y-%m} SKIPPED — no rows returned.", flush=True)
                continue

            month_start_ts = pd.Timestamp(current_month_start)
            month_end_ts = pd.Timestamp(current_month_end)
            datasource_data = datasource_data[
                (datasource_data.index >= month_start_ts) &
                (datasource_data.index < month_end_ts)
            ]
            if datasource_data.empty:
                print(f"  {month:%Y-%m} SKIPPED — no in-month rows returned.", flush=True)
                continue

            datasource_data.index.name = "Date"
            part = parts_dir / f"{month:%Y-%m}.parquet"
            prior = pd.read_parquet(part) if part.exists() else None
            atomic_parquet(preserve_merge(prior, datasource_data), part)
            part_files[f"{month:%Y-%m}"] = part
            part_indices[f"{month:%Y-%m}"] = cached_index(part)
            save_month_receipt(datasource_file_path, receipts, month.to_period('M'),
                               stored.union(part_indices[f'{month:%Y-%m}']))
            del datasource_data, prior
            print(f"  {month:%Y-%m} saved; existing raw download caches retained.", flush=True)

    if part_files:
        merge_month_parts(datasource_file_path, part_files)

        for part in part_files.values():
            part.unlink()
        if parts_dir.exists() and not any(parts_dir.iterdir()):
            parts_dir.rmdir()
    return datasource_file_path

def _month_compiler(datasource_fetch_function, start_date, end_date,
                    datasource_file_path, fallback_fetch_function=None,
                    cache_dir=Path("Pre_processing/temporary_cache"), retry_known_gaps=None):
    from EPF.run_storage import file_lock
    if retry_known_gaps is None:
        from EPF import variables
        retry_known_gaps = variables.RETRY_KNOWN_SOURCE_GAPS
    path = Path(datasource_file_path)

    with file_lock(path.with_suffix('.lock')):
        from EPF import variables
        if not variables.SOURCE_DOWNLOADS_ENABLED:
            from EPF.source_cache import prepare_local_source
            return prepare_local_source(path, start_date, end_date, monthly=True,
                                        audit_dir=variables.RUN_DIR / 'data_coverage')
        return _month_compiler_locked(datasource_fetch_function, start_date, end_date,
                                      path, fallback_fetch_function, cache_dir, retry_known_gaps)

"""
A generic function to fetch datasource data in one shot
"""

def _one_shot_compiler(
        datasource_fetch_function: callable,
        start_date:pd.Timestamp,
        end_date:pd.Timestamp,
        datasource_file_path:Path,
        local_snapshot_files=None,
        ):

    import json
    from EPF.run_storage import file_lock, atomic_text
    from EPF.progress import tqdm
    from EPF.source_cache import cached_index, missing_month_ranges, preserve_merge, atomic_parquet
    from EPF.source_cache import file_stamp, local_snapshot_state, load_snapshot_receipt
    path = Path(datasource_file_path)
    with file_lock(path.with_suffix('.lock')):
        from EPF import variables
        if not variables.SOURCE_DOWNLOADS_ENABLED:
            from EPF.source_cache import prepare_local_source
            return prepare_local_source(path, start_date, end_date,
                                        audit_dir=variables.RUN_DIR / 'data_coverage')
        snapshot = local_snapshot_state(local_snapshot_files, datasource_fetch_function) if local_snapshot_files else None
        receipt_path = path.with_suffix('.local_snapshot.json')
        receipt = load_snapshot_receipt(receipt_path)
        if (snapshot and all(value is not None for value in snapshot.values())
                and path.exists() and receipt.get('inputs') == snapshot
                and receipt.get('output') == file_stamp(path)):
            print(f"{path.name}: local snapshot already processed; no reload or rewrite. Dates absent from the local files remain unavailable.", flush=True)
            return path
        index = cached_index(path, start_date, end_date)
        from EPF.source_availability import confirmed_missing_ranges
        unavailable = confirmed_missing_ranges(path, start_date, end_date,
                                                retry_known_gaps=variables.RETRY_KNOWN_SOURCE_GAPS)
        gaps = missing_month_ranges(index, start_date, end_date, unavailable_ranges=unavailable)
        if not gaps and not snapshot:
            print(f"{path.name}: requested dates already cached; no download or rewrite.", flush=True)
            return path
        old = pd.read_parquet(path) if path.exists() else None

        if snapshot:
            gaps = [(pd.Timestamp(start_date), pd.Timestamp(end_date))]
        for lo, hi in tqdm(gaps, desc=path.stem, unit='range'):
            print(f"{path.name}: filling missing coverage in {lo} to {hi} (end exclusive).", flush=True)
            downloaded = datasource_fetch_function(lo, hi)
            if downloaded is None or downloaded.empty:
                raise ValueError(f"No source data returned for {path.name}; existing cache preserved")
            merged = preserve_merge(old, downloaded)
            merged.index.name = old.index.name if old is not None else "SETTLEMENTDATE"
            if old is None or not merged.equals(old):
                atomic_parquet(merged, path)
            else:
                print(f"{path.name}: source returned no new values; existing file unchanged.", flush=True)
            old = merged
        if snapshot:
            if local_snapshot_state(local_snapshot_files, datasource_fetch_function) != snapshot:
                raise RuntimeError('Local source files changed during processing; retry to read the new snapshot.')
            atomic_text(receipt_path, json.dumps({'inputs': snapshot, 'output': file_stamp(path)}, indent=2) + '\n')
    return path

"""
Datasource 1
"""
def _dispatch_price(start: str, end: str, cache_dir="Pre_processing/temporary_cache"):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    region_columns = {"NSW1": "nsw_price", "QLD1": "qld_price", "VIC1": "vic_price", "SA1": "sa_price"}

    def _API_call():

        API_response = nemosis.dynamic_data_compiler(
            start_time=(pd.Timestamp(start) - pd.Timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M:%S"),
            end_time=end,
            table_name="DISPATCHPRICE",
            raw_data_location=str(cache_dir),
            select_columns=["SETTLEMENTDATE", "REGIONID", "RRP"],
            filter_cols=["REGIONID"],
            filter_values=[list(region_columns.keys())],
            fformat="feather",
            keep_csv=False,
        )

        return API_response

    def _clean_up(API_response):

        API_response["SETTLEMENTDATE"] = pd.to_datetime(API_response["SETTLEMENTDATE"])
        API_response["RRP"] = pd.to_numeric(API_response["RRP"], errors="coerce")

        API_response = (
            API_response.groupby(["SETTLEMENTDATE", "REGIONID"])["RRP"]
            .mean()
            .unstack("REGIONID")
            .resample("5min").mean()
            .asfreq("5min")
        )

        API_response = API_response.rename(columns=region_columns)

        return API_response

    data = _API_call()
    data_clean = _clean_up(data)
    data_clean.index.name = "Date"
    return data_clean

"""
Datasource 2
"""
def _dispatch_region_sum(start: str, end: str, cache_dir="Pre_processing/temporary_cache"):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    RAW_FIELDS    = ["TOTALDEMAND", "AVAILABLEGENERATION", "NETINTERCHANGE", "DEMANDFORECAST", "DISPATCHABLEGENERATION"]
    REGION_SUFFIX = {"NSW1": "_nsw", "QLD1": "_qld", "VIC1": "_vic", "SA1": "_sa"}

    def _API_call():

        API_response = nemosis.dynamic_data_compiler(
            start_time=(pd.Timestamp(start) - pd.Timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M:%S"),
            end_time=end,
            table_name="DISPATCHREGIONSUM",
            raw_data_location=str(cache_dir),
            select_columns=["SETTLEMENTDATE", "REGIONID"] + RAW_FIELDS,
            filter_cols=["REGIONID"],
            filter_values=[list(REGION_SUFFIX.keys())],
            fformat="feather",
            keep_csv=False,
        )

        return API_response

    def _clean_up(API_response):

        OUTPUT_FIELDS = ["demand", "avail_gen", "interchange", "demand_forecast", "dispatch_gen"]

        API_response["SETTLEMENTDATE"] = pd.to_datetime(API_response["SETTLEMENTDATE"])

        for col in RAW_FIELDS:
            API_response[col] = pd.to_numeric(API_response[col], errors="coerce")

        region_frames = []
        for region, suffix in REGION_SUFFIX.items():
            rdf = API_response[API_response["REGIONID"] == region][["SETTLEMENTDATE"] + RAW_FIELDS].copy()
            rdf = (
                rdf.set_index("SETTLEMENTDATE")
                .sort_index()
                .resample("5min")
                .mean(numeric_only=True)
            )
            rdf.columns = [f"{name}{suffix}" for name in OUTPUT_FIELDS]
            region_frames.append(rdf)

        API_response = pd.concat(region_frames, axis=1).sort_index()

        return API_response

    data = _API_call()
    data_clean = _clean_up(data)
    data_clean.index.name = "Date"
    return data_clean

def _nem_registration_and_exemption_list():

    def _API_call():
        cache_path = Path("Pre_processing/temporary_cache") / "NEM Registration and Exemption List.xlsx"
        url = "https://www.aemo.com.au/-/media/files/electricity/nem/participant_information/nem-registration-and-exemption-list.xlsx"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(cache_path, "wb") as f:
            f.write(resp.read())
        try:
            df = pd.read_excel(cache_path, sheet_name="PU and Scheduled Loads", engine="openpyxl", header=0)
        finally:
            cache_path.unlink(missing_ok=True)
        return df

    def _clean_up(df):
        df = df[df["Dispatch Type"].astype(str).str.upper() != "LOAD"]
        df = df[df["DUID"].astype(str).str.upper() != "-"].copy()
        df["DUID"] = df["DUID"].astype(str).str.strip()
        df["Fuel Source - Primary"] = df["Fuel Source - Primary"].fillna("").astype(str).str.strip()
        df = df[df["Fuel Source - Primary"] != ""].copy()
        df = df[df["Category"].astype(str).str.strip().str.upper() == "MARKET"].copy()
        return df

    def _assign_fuel_type(df):
        mask = df["Fuel Source - Primary"].str.lower().str.contains("biomass", na=False)
        df.loc[mask, "Fuel Source - Primary"] = "Biomass"

        fossil_mask = df["Fuel Source - Primary"].astype(str).str.strip().str.lower().eq("fossil")
        coal_mask = df["Fuel Source - Descriptor"].astype(str).str.strip().isin({"Black Coal", "Brown Coal", "Coal Seam Methane"})

        df.loc[fossil_mask & coal_mask, "Fuel Source - Primary"] = "Coal"
        df.loc[fossil_mask & ~coal_mask, "Fuel Source - Primary"] = "Gas"

        df["Region"] = (df["Region"].astype(str).str.strip().str.replace(r"1$", "", regex=True))

        return df[["Region", "Participant", "Station Name", "DUID","Classification","Fuel Source - Primary"]].reset_index(drop=True)

    df = _API_call()
    df = _clean_up(df)
    df = _assign_fuel_type(df)
    df.to_parquet("Processed_data/0_nem_duid_mapping.parquet")
    return df

"""
Datasource 3
"""
def _generation_fuel(start: str, end: str, cache_dir="Pre_processing/temporary_cache"):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    def _API_call(duid_to_col):
        API_response = nemosis.dynamic_data_compiler(
            start_time=(pd.Timestamp(start) - pd.Timedelta(minutes=5)).strftime("%Y/%m/%d %H:%M:%S"),
            end_time=end,
            table_name="DISPATCH_UNIT_SCADA",
            raw_data_location=str(cache_dir),
            select_columns=["SETTLEMENTDATE", "DUID", "SCADAVALUE"],
            filter_cols=["DUID"],
            filter_values=[sorted(duid_to_col.keys())],
            fformat="feather",
            keep_csv=False,
        )
        return API_response

    def _clean_up(API_response, duid_to_col):
        battery_duids = {duid for duid, col in duid_to_col.items() if col.startswith("battery_mw_")}

        API_response["SETTLEMENTDATE"] = pd.to_datetime(API_response["SETTLEMENTDATE"])
        API_response["SCADAVALUE"]     = pd.to_numeric(API_response["SCADAVALUE"], errors="coerce")
        API_response["_col"]           = API_response["DUID"].map(duid_to_col)
        API_response = API_response[API_response["_col"].notna()].copy()

        API_response["_target"] = API_response["_col"]
        API_response["_value"]  = API_response["SCADAVALUE"].clip(lower=0)
        is_battery = API_response["DUID"].isin(battery_duids)
        if is_battery.any():
            charge    = is_battery & (API_response["SCADAVALUE"] < 0)
            discharge = is_battery & (API_response["SCADAVALUE"] >= 0)
            API_response.loc[charge,    "_target"] = API_response.loc[charge,    "_col"].str.replace("battery_mw_", "battery_charge_mw_",    regex=False)
            API_response.loc[charge,    "_value"]  = -API_response.loc[charge,   "SCADAVALUE"]
            API_response.loc[discharge, "_target"] = API_response.loc[discharge, "_col"].str.replace("battery_mw_", "battery_discharge_mw_", regex=False)
            API_response.loc[discharge, "_value"]  = API_response.loc[discharge, "SCADAVALUE"].clip(lower=0)

        API_response = (
            API_response.groupby(["SETTLEMENTDATE", "_target"])["_value"]
            .sum()
            .unstack("_target")
            .resample("5min").mean()
            .fillna(0)
        )

        all_regions  = sorted({col.split("_mw_")[1] for col in duid_to_col.values()})
        all_fuels    = sorted({col.split("_mw_")[0] for col in duid_to_col.values() if not col.startswith("battery_mw_")})
        has_battery  = any(col.startswith("battery_mw_") for col in duid_to_col.values())
        non_battery  = [f"{fuel}_mw_{region}" for fuel in all_fuels for region in all_regions]
        battery_cols = [f"battery_{d}_mw_{region}" for d in ("charge", "discharge") for region in all_regions] if has_battery else []
        all_expected = sorted(set(non_battery + battery_cols), key=lambda c: (c.split("_mw_")[1], c.split("_mw_")[0]))
        API_response = API_response.reindex(columns=all_expected, fill_value=0.0)

        return API_response

    duid_map = pd.read_parquet("Processed_data/0_nem_duid_mapping.parquet")
    duid_map = duid_map[~duid_map["Region"].str.upper().isin({"TAS"})]
    def _fuel_key(fuel: str) -> str:
        f = fuel.lower().strip()
        return "battery" if "battery" in f else f
    duid_to_col = {
        row["DUID"]: f"{_fuel_key(row['Fuel Source - Primary'])}_mw_{row['Region'].lower()}"
        for _, row in duid_map.iterrows()
    }
    data = _API_call(duid_to_col)
    data_clean = _clean_up(data, duid_to_col)
    data_clean.index.name = "Date"
    return data_clean

"""
Datasource 4
"""

def _STTM_DWGM(start: str, end: str):

    def _load_1():
        request = urllib.request.Request(
            "https://www.aemo.com.au/-/media/files/gas/sttm/data/sttm-price-and-withdrawals.xlsx",
            headers={"User-Agent": "Mozilla/5.0"},
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            data = openpyxl.load_workbook(io.BytesIO(response.read()), read_only=True, data_only=True)

        return data

    def _load_2():
        request = urllib.request.Request(
            "https://www.aemo.com.au/-/media/files/gas/dwgm/dwgm-prices-and-demand.xlsx",
            headers={"User-Agent": "Mozilla/5.0"},
        )

        with urllib.request.urlopen(request, timeout=60) as response:
            data = openpyxl.load_workbook(io.BytesIO(response.read()), read_only=True, data_only=True)

        return data

    def _process(data1, data2):

        idx = pd.date_range(start=start, end=end, freq="5min", name="Date")

        sheets = {
            "SYD price and withdrawals": "gas_price_nsw",
            "ADL price and withdrawals": "gas_price_sa",
            "BRI price and withdrawals": "gas_price_qld",
        }

        data_clean = {}
        for sheet_name, col_name in sheets.items():
            rows = [(pd.Timestamp(r[0]), float(r[1])) for r in data1[sheet_name].iter_rows(min_row=2, values_only=True) if r[0] is not None and r[1] is not None]
            daily = pd.Series(dict(rows))
            data_clean[col_name] = daily.reindex(idx.normalize()).set_axis(idx).ffill()

        rows_vic = [(pd.Timestamp(r[0]) + pd.Timedelta(hours=int(r[1])), float(r[2])) for r in data2["Prices"].iter_rows(min_row=2, values_only=True) if r[0] is not None and r[1] is not None and r[2] is not None]
        dwgm = pd.Series(dict(rows_vic), name="gas_price_vic").sort_index()
        dwgm.index += pd.Timedelta(days=1)  
        data_clean["gas_price_vic"] = dwgm.reindex(idx, method="ffill")

        return pd.DataFrame(data_clean, index=idx)

    data1, data2 = _load_1(), _load_2()
    data_clean = _process(data1,data2)
    return data_clean

"""
Datasource 5
"""

def _weather(start: str, end: str):

    def _load():
        sydney    = pd.read_csv("Pre_processing/weather_data/NSW weather.csv")
        brisbane  = pd.read_csv("Pre_processing/weather_data/QLD weather.csv")
        melbourne = pd.read_csv("Pre_processing/weather_data/VIC weather.csv")
        adelaide  = pd.read_csv("Pre_processing/weather_data/SA weather.csv")

        return sydney, brisbane, melbourne, adelaide

    def _process(data: pd.DataFrame, city: str) -> pd.DataFrame:
        data["datetime"] = pd.to_datetime(data["datetime"])
        data = data.set_index("datetime").sort_index()
        data = data[~data.index.duplicated(keep="first")]
        data = data.rename(columns={col: f"{str(col).strip().lower().replace(' ', '')}_{city}" for col in data.columns})
        data = data.apply(pd.to_numeric, errors="coerce")
        data = data.dropna(axis=1, how="all")

        return data.resample("5min").ffill()

    sydney, brisbane, melbourne, adelaide = _load()

    sydney    = _process(sydney, "sydney")
    brisbane  = _process(brisbane, "brisbane")
    melbourne = _process(melbourne, "melbourne")
    adelaide  = _process(adelaide,  "adelaide")

    data_clean = pd.concat([sydney, brisbane, melbourne, adelaide], axis=1)
    data_clean.index.name = "Date"

    return data_clean

def _nemseer_pull(
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        datasource_file_path: Path,
        nemseer_forecast_type: str,
        nemseer_table_name: str,
        value_cols: list,
        run_col: str,
        interval_col: str,
        entity_col: str,
        cache_dir: Path = Path("Pre_processing/temporary_cache"),
        fetch_only: bool = False,
        ):

    cache_dir = Path(cache_dir)

    def _repeat_logic(start: str, end: str, _use_backup: bool = False, _use_mmsdm: bool = False):

        modified_start = (pd.Timestamp(start) - pd.Timedelta(days=7)).strftime("%Y/%m/%d %H:%M")

        def _API_call_default():

            (cache_dir / "raw").mkdir(parents=True, exist_ok=True)
            (cache_dir / "processed").mkdir(parents=True, exist_ok=True)

            def get_special_dates():

                run_end_ts = pd.Timestamp(end[:16])
                current_trading_day_end = run_end_ts.normalize() + pd.Timedelta(hours=4)
                if run_end_ts >= current_trading_day_end:
                    current_trading_day_end += pd.Timedelta(days=1)
                return current_trading_day_end.strftime("%Y/%m/%d %H:%M")

            forecasted_end = get_special_dates()

            subprocess_code = textwrap.dedent(f"""
                import logging
                logging.getLogger("nemseer").setLevel(logging.WARNING)
                import pandas as pd
                pd.options.future.infer_string = False
                import nemseer, sys
                data = nemseer.compile_data(
                    run_start={modified_start!r},
                    run_end={end[:16]!r},
                    forecasted_start={modified_start!r},
                    forecasted_end={forecasted_end!r},
                    raw_cache={str(cache_dir / "raw")!r},
                    processed_cache={str(cache_dir / "processed")!r},
                    forecast_type={nemseer_forecast_type!r},
                    tables=[{nemseer_table_name!r}],
                )
                df = data[{nemseer_table_name!r}]
                if df is None or df.empty:
                    raise ValueError("nemseer returned no data")
                df.reset_index().to_csv(sys.stdout, index=False)
            """)

            path = nemseer_python()

            with tempfile.TemporaryFile(mode="w+t") as output:
                result = subprocess.run(
                    [path, "-c", subprocess_code],
                    stdout=output, stderr=subprocess.PIPE, text=True, cwd=Path.cwd(),
                    env=subprocess_environment(),
                )
                output.seek(0)
                if result.returncode != 0 or not output.read(1):
                    raise RuntimeError(f"nemseer subprocess failed:\n{result.stderr}")
                output.seek(0)
                return pd.read_csv(output)

        def _API_call_backup():

            import re
            import csv as csv_mod

            ARCHIVE_ROOTS = {
                "PREDISPATCH": "https://nemweb.com.au/Reports/ARCHIVE/Predispatch_Reports/",
            }
            if nemseer_forecast_type not in ARCHIVE_ROOTS:
                raise RuntimeError(
                    f"Per-run backup not supported for forecast type '{nemseer_forecast_type}'. "
                    "Only PREDISPATCH is implemented."
                )

            root         = ARCHIVE_ROOTS[nemseer_forecast_type]
            window_start = pd.Timestamp(modified_start[:16])
            window_end   = pd.Timestamp(end[:16])

            req = urllib.request.Request(root, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                html = resp.read().decode("utf-8", errors="replace")

            zip_urls = []
            for href in re.findall(r'href=["\']([^"\']*\.zip)["\']', html, re.IGNORECASE):
                fname = href.rsplit("/", 1)[-1]

                m = re.search(r"PUBLIC_PREDISPATCH_(\d{8})_(\d{8})\.zip", fname, re.IGNORECASE)
                if not m:
                    continue
                try:
                    zip_start = pd.to_datetime(m.group(1), format="%Y%m%d")
                    zip_end   = pd.to_datetime(m.group(2), format="%Y%m%d") + pd.Timedelta(days=1)
                except Exception:
                    continue

                if zip_start < window_end and zip_end > window_start:
                    full_url = href if href.startswith("http") else root + fname
                    zip_urls.append((zip_start, full_url))

            if not zip_urls:
                raise RuntimeError(
                    f"Backup: no weekly ZIP files found overlapping {window_start} to "
                    f"{window_end} at {root}. The archive only retains ~12 months of data."
                )

            print(f"    Backup archive: found {len(zip_urls)} weekly ZIP(s) — downloading and parsing...", flush=True)

            PREDISPATCH_TABLE_MAP = {
                "PRICE":             ("PDREGION",       {"PREDISPATCHSEQNO": run_col, "PERIODID": interval_col}),
                "REGIONSUM":         ("PDREGION",       {"PREDISPATCHSEQNO": run_col, "PERIODID": interval_col}),
                "INTERCONNECTORRES": ("PDINTERCONNECT", {"PREDISPATCHSEQNO": run_col, "PERIODID": interval_col}),
            }
            table_entry      = PREDISPATCH_TABLE_MAP.get(nemseer_table_name.upper())
            archive_table_id = table_entry[0] if table_entry else nemseer_table_name.upper()
            archive_col_map  = table_entry[1] if table_entry else {}  

            nemseer_cols       = [run_col, interval_col, entity_col] + value_cols
            nemseer_to_archive = {v: k for k, v in archive_col_map.items()}
            archive_want       = {nemseer_to_archive.get(c, c).upper(): c for c in nemseer_cols}

            all_rows          = []
            seen_tables       = set()
            first_csv_preview = []

            def _parse_text(text):
                header      = None
                col_indices = {}
                for row in csv_mod.reader(text.splitlines()):
                    if not row:
                        continue
                    rec = row[0].upper()
                    if rec == "I":

                        if len(row) > 1: seen_tables.add(row[1].upper())
                        if len(row) > 2: seen_tables.add(row[2].upper())
                    if len(row) < 5:
                        continue

                    table_here = (
                        row[1].upper() == archive_table_id or
                        row[2].upper() == archive_table_id
                    )
                    if rec == "I" and table_here:
                        header      = [c.upper() for c in row[4:]]
                        col_indices = {col: i for i, col in enumerate(header)}
                    elif rec == "D" and col_indices and table_here:
                        vals = row[4:]
                        r    = {
                            orig: vals[col_indices[up]]
                            for up, orig in archive_want.items()
                            if up in col_indices and col_indices[up] < len(vals)
                        }
                        if len(r) == len(archive_want):
                            all_rows.append(r)

            def _extract_recursive(zf, depth=0):

                for name in zf.namelist():
                    if name.upper().endswith(".CSV"):
                        try:
                            with zf.open(name) as f:
                                text = f.read().decode("utf-8", errors="replace")

                            if not first_csv_preview:
                                first_csv_preview.extend(text.splitlines()[:8])
                            _parse_text(text)
                        except Exception as e:
                            print(f"      Warning: could not parse CSV {name}: {e}", flush=True)
                    elif name.upper().endswith(".ZIP") and depth < 3:
                        try:
                            with zf.open(name) as inner_bytes:
                                with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as inner_zf:
                                    _extract_recursive(inner_zf, depth + 1)
                        except Exception as e:
                            print(f"      Warning: could not open nested ZIP {name}: {e}", flush=True)

            for file_num, (_, url) in enumerate(tqdm(sorted(zip_urls), desc='Archive downloads', unit='file'), 1):
                print(f"    Backup archive: downloading weekly ZIP {file_num}/{len(zip_urls)}...", flush=True)
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        zdata = resp.read()
                    with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                        _extract_recursive(zf)
                except Exception as e:
                    print(f"      Warning: failed to download/process {url.rsplit('/', 1)[-1]}: {e}", flush=True)

            if not all_rows:
                preview_str = "\n".join(first_csv_preview) if first_csv_preview else "(no CSVs reached)"
                raise RuntimeError(
                    f"Backup archive: no rows parsed for table '{nemseer_table_name}' "
                    f"(archive ID: '{archive_table_id}') between {window_start} and {window_end}.\n"
                    f"  Tables found in I-records: {sorted(t for t in seen_tables if t)}\n"
                    f"  Archive want columns: {sorted(archive_want)}\n"
                    f"  First CSV preview:\n{preview_str}"
                )

            return pd.DataFrame(all_rows)

        def _API_call_mmsdm():
            from EPF.aemo_archives import forecast_rows

            return forecast_rows(nemseer_forecast_type, nemseer_table_name, value_cols,
                                 run_col, interval_col, entity_col, modified_start, end,
                                 required_start=start)

        def _clean_up(API_response):
            from EPF.forecast_alignment import align_forecasts
            origins = pd.date_range(start[:16], end[:16], freq="5min", name="Date")
            return align_forecasts(API_response, origins, run_col=run_col,
                interval_col=interval_col, entity_col=entity_col, value_cols=value_cols,
                forecast_type=nemseer_forecast_type)

        if _use_mmsdm:
            data = _API_call_mmsdm()
        elif _use_backup:
            data = _API_call_backup()
        else:
            data = _API_call_mmsdm()  
        data_clean = _clean_up(data)
        return data_clean

    def _repeat_logic_backup(start: str, end: str):
        try:

            return _repeat_logic(start, end, _use_mmsdm=True)
        except Exception as e:
            if nemseer_forecast_type.upper() != 'PREDISPATCH':
                raise
            print(f"  MMSDM monthly archive failed ({e}) — trying per-run archive...", flush=True)
            try:
                return _repeat_logic(start, end, _use_backup=True)
            except Exception as backup_error:

                raise RuntimeError(
                    f"Monthly archive failed: {e}; per-run archive failed: {backup_error}"
                ) from backup_error

    if fetch_only:

        return _repeat_logic(pd.Timestamp(start_date).strftime('%Y/%m/%d %H:%M:%S'),
                             pd.Timestamp(end_date).strftime('%Y/%m/%d %H:%M:%S'),
                             _use_mmsdm=True)

    _month_compiler(
        datasource_fetch_function = _repeat_logic,
        start_date = start_date,
        end_date = end_date,
        datasource_file_path = datasource_file_path,
        fallback_fetch_function = _repeat_logic_backup,
        cache_dir = cache_dir,
    )

#                 text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")

