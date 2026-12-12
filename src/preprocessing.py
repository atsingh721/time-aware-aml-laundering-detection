"""Chunked ingestion for the supplied IBM synthetic AML transaction data."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

AML_SOURCE_COLUMNS = ["Timestamp", "FromBank", "FromAccount", "ToBank", "ToAccount",
                      "AmountReceived", "ReceivingCurrency", "AmountPaid", "PaymentCurrency",
                      "PaymentFormat", "IsLaundering"]
AML_STR_COLUMNS = ["FromBank", "FromAccount", "ToBank", "ToAccount", "ReceivingCurrency",
                   "PaymentCurrency", "PaymentFormat"]
TARGET = "IsLaundering"
TIME_COLUMN = "Timestamp"


def prepare_aml_parquet(source: str | Path, output_dir: str | Path = "data/processed/aml", *, chunksize: int = 500_000) -> dict:
    """Convert the compressed 45M-row source to typed parquet in bounded chunks.

    The input file remains in its supplied location. Per-row source order is retained
    only as a deterministic tie-break for equal minute-resolution timestamps; it is
    never made available to the model.
    """
    import bz2
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"AML source file not found: {source}")
    if source.suffix.lower() != ".bz2":
        raise ValueError("Expected the supplied .bz2 compressed transaction file")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    parts = sorted(root.glob("part-*.parquet"))
    stat = source.stat()
    if manifest_path.is_file() and parts:
        old = json.loads(manifest_path.read_text())
        if old.get("schema_version") == 2 and old.get("source_path") == str(source) and old.get("source_size") == stat.st_size and old.get("source_mtime_ns") == stat.st_mtime_ns:
            return old
        for part in parts:
            part.unlink()
    elif parts:
        for part in parts:
            part.unlink()
    dtype = {"FromBank": "string", "FromAccount": "string", "ToBank": "string", "ToAccount": "string",
             "AmountReceived": "string", "ReceivingCurrency": "string", "AmountPaid": "string",
             "PaymentCurrency": "string", "PaymentFormat": "string", "IsLaundering": "int8"}
    total = 0
    for chunk_no, chunk in enumerate(pd.read_csv(source, compression="bz2", header=0, names=AML_SOURCE_COLUMNS,
                                                  dtype=dtype, chunksize=chunksize, low_memory=False,
                                                  parse_dates=["Timestamp"], date_format="%Y/%m/%d %H:%M")):
        if chunk["Timestamp"].isna().any():
            raise ValueError(f"Invalid Timestamp values found near source row {total:,}")
        if chunk[TARGET].isna().any() or not chunk[TARGET].isin([0, 1]).all():
            raise ValueError("Is Laundering must contain only 0/1 labels")
        for col in AML_STR_COLUMNS:
            chunk[col] = chunk[col].replace({"(null)": pd.NA, "": pd.NA}).astype("string")
        for col in ["AmountReceived", "AmountPaid"]:
            chunk[col] = pd.to_numeric(chunk[col].replace({"(null)": pd.NA, "": pd.NA}), errors="coerce").astype("float32")
        chunk["_source_row"] = np.arange(total, total + len(chunk), dtype=np.int64)
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        pq.write_table(table, root / f"part-{chunk_no:04d}.parquet", compression="zstd", row_group_size=100_000)
        total += len(chunk)
        if (chunk_no + 1) % 10 == 0:
            print(f"Converted {total:,} source rows to parquet", flush=True)
    manifest = {"schema_version": 2, "dataset": "IBM synthetic AML-Data (Dataset A, 45M transactions, Feb 2021 release)",
                "source_path": str(source), "source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                "rows": total, "target": TARGET, "time_column": TIME_COLUMN,
                "source_rows_are_not_chronologically_sorted": True,
                "tie_break": "Original file row order only within the same minute Timestamp; excluded from predictors."}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def sort_aml_with_history(parquet_dir: str | Path = "data/processed/aml",
                          output_path: str | Path = "data/processed/aml_sorted.parquet",
                          memory_limit: str = "4GB", threads: int = 4) -> Path:
    """External-sort rows and build prediction-time, prior-only account aggregates."""
    import duckdb
    root, output = Path(parquet_dir).resolve(), Path(output_path).resolve()
    parts = sorted(root.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"Prepared AML parquet parts not found in {root}; run the dataset preparation first")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.unlink(missing_ok=True)
    temp = output.parent / "duckdb_temp"
    temp.mkdir(exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    con.execute(f"SET temp_directory='{temp.as_posix()}'")
    files_sql = "[" + ",".join("'" + p.as_posix().replace("'", "''") + "'" for p in parts) + "]"
    out_sql = output.as_posix().replace("'", "''")
    con.execute(f"""
        COPY (
          SELECT Timestamp, FromBank, FromAccount, ToBank, ToAccount,
                 AmountReceived, ReceivingCurrency, AmountPaid, PaymentCurrency,
                 PaymentFormat, IsLaundering, _source_row,
                 count(*) OVER (
                   PARTITION BY FromBank, FromAccount ORDER BY Timestamp, _source_row
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                 ) AS source_prior_count,
                 avg(AmountPaid) OVER (
                   PARTITION BY FromBank, FromAccount, PaymentCurrency ORDER BY Timestamp, _source_row
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                 ) AS source_prior_avg_paid,
                 count(*) OVER (
                   PARTITION BY ToBank, ToAccount ORDER BY Timestamp, _source_row
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                 ) AS destination_prior_count
          FROM read_parquet({files_sql})
          ORDER BY Timestamp, _source_row
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 250000)
    """)
    con.close()
    return output


def aml_quality_summary(frame: pd.DataFrame) -> dict:
    return {"rows": int(len(frame)), "columns": int(len(frame.columns)),
            "positive_count": int(frame[TARGET].sum()),
            "positive_rate": float(frame[TARGET].mean()),
            "missing_fraction": frame.isna().mean().sort_values(ascending=False)}


def load_aml_preview(parquet_path: str | Path = "data/processed/aml_sorted.parquet", limit: int = 50_000) -> pd.DataFrame:
    """Read a bounded, chronological sample for interactive local EDA."""
    import duckdb
    path = Path(parquet_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Prepared AML parquet file not found: {path}. Run `python -m src.train --source <path-to-bz2>` first.")
    con = duckdb.connect()
    columns = set(con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [path.as_posix()]).df()["column_name"])
    tie_break = ", _source_row" if "_source_row" in columns else ""
    frame = con.execute(f"SELECT * FROM read_parquet(?) ORDER BY Timestamp{tie_break} LIMIT ?", [path.as_posix(), int(limit)]).df()
    con.close()
    return frame
