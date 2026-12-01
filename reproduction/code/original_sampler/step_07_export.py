from numbers import Integral
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from tqdm.auto import tqdm
from .storage import storage_path

class SampleExporter:

    @staticmethod
    def to_csv(
        samples: pd.DataFrame,
        output_path: Path | str,
        *,
        float32: bool,
        chunk_rows: int = 50_000,
        progress: bool = True,
        engine: str = "auto",
    ) -> Path:

        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, Integral) or chunk_rows < 1:
            raise ValueError("chunk_rows must be a positive integer")
        if engine not in {"auto", "pyarrow", "pandas"}:
            raise ValueError("engine must be 'auto', 'pyarrow', or 'pandas'")
        if "Date" not in samples.columns:
            raise ValueError("Samples must contain a Date column")

        destination = storage_path(output_path)
        compressed = destination.suffix.lower() in {
            ".gz", ".bz2", ".zip", ".xz", ".zst", ".tar",
        }
        pa = arrow_csv = None
        if engine != "pandas" and not compressed:
            try:
                import pyarrow as pa
                import pyarrow.csv as arrow_csv
            except ImportError:
                if engine == "pyarrow":
                    raise ImportError("The pyarrow CSV engine requires pyarrow to be installed") from None
                pa = arrow_csv = None

        value_columns = [column for column in samples.columns if column != "Date"]
        columns = ["Date", *value_columns]

        def prepare(chunk: pd.DataFrame) -> pd.DataFrame:
            output = chunk.loc[:, columns]
            if float32:
                casts = {column: "float32" for column in value_columns
                         if output[column].dtype != "float32"}
                if casts:
                    output = output.astype(casts)
            if pa is None and pd.api.types.is_datetime64_any_dtype(output["Date"].dtype):

                dates = output["Date"]
                output = output.assign(Date=pd.Series(
                    dates.to_numpy().astype(str), index=dates.index,
                ).mask(dates.isna()))
            return output

        destination.parent.mkdir(parents=True, exist_ok=True)

        suffix = "".join(destination.suffixes)
        with NamedTemporaryFile(dir=destination.parent, prefix=".csv-export-", suffix=suffix,
                                delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            label = "CSV export (Arrow)" if pa is not None else "CSV export (pandas)"
            with tqdm(total=len(samples), desc=label, unit="rows", disable=not progress) as bar:
                if compressed:
                    prepare(samples).to_csv(temporary_path, index=False, chunksize=chunk_rows)
                    bar.update(len(samples))
                elif pa is not None:
                    schema = pa.Table.from_pandas(prepare(samples.iloc[:0]), preserve_index=False).schema
                    with arrow_csv.CSVWriter(str(temporary_path), schema) as writer:
                        for start in range(0, len(samples), chunk_rows):
                            chunk = prepare(samples.iloc[start:start + chunk_rows])
                            writer.write_table(pa.Table.from_pandas(
                                chunk, schema=schema, preserve_index=False, nthreads=1,
                            ))
                            bar.update(len(chunk))
                else:
                    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
                        prepare(samples.iloc[:0]).to_csv(handle, index=False)
                        for start in range(0, len(samples), chunk_rows):
                            chunk = prepare(samples.iloc[start:start + chunk_rows])
                            chunk.to_csv(handle, index=False, header=False)
                            bar.update(len(chunk))
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
        return destination
