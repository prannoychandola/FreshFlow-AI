"""Pinned upstream data and strict validation; no future-derived sampling."""
from __future__ import annotations
import hashlib
import json
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REVISION = "08c1fab7f9257bc73679d415d65d644165d351d4"
SOURCE = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"
HASHES = {
    "train": "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
    "eval": "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
}
KEYS = ["store_id", "product_id"]
COLUMNS = ["city_id", *KEYS, "first_category_id", "dt", "hours_sale",
           "hours_stock_status", "stock_hour6_22_cnt", "discount",
           "avg_temperature", "precpt"]
OPEN_SLICE = slice(6, 22)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def ensure_data(raw: Path, download: bool = False) -> dict[str, str]:
    raw.mkdir(parents=True, exist_ok=True)
    for split, checksum in HASHES.items():
        path = raw / f"{split}.parquet"
        if not path.exists() and download:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{SOURCE}/resolve/{REVISION}/data/{split}.parquet", tmp)
            if sha256(tmp) != checksum:
                tmp.unlink()
                raise ValueError(f"Checksum mismatch for downloaded {split}")
            tmp.replace(path)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; rerun with --download")
        if sha256(path) != checksum:
            raise ValueError(f"Checksum mismatch for {path}")
    return dict(HASHES)

def ranked_sample(raw: Path, n: int, seed: int) -> list[int]:
    table = pq.read_table(raw / "train.parquet", columns=KEYS)
    df = table.to_pandas().drop_duplicates()
    if not 1 <= n <= len(df):
        raise ValueError(f"Sample size must be in 1..{len(df)}")
    keys = (df.store_id * 1_000_000 + df.product_id).astype(int)
    return sorted(keys, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).digest())[:n]

def stable_sample(raw: Path, n: int, seed: int) -> list[int]:
    return sorted(ranked_sample(raw,n,seed))

def load_sample(raw: Path, n: int, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    keys = stable_sample(raw, n, seed)
    selected = pa.array(keys, type=pa.int64())
    frames = []
    for split in HASHES:
        file = pq.ParquetFile(raw / f"{split}.parquet")
        for batch in file.iter_batches(batch_size=64_000, columns=COLUMNS):
            key = pc.add(pc.multiply(batch.column("store_id"), 1_000_000), batch.column("product_id"))
            mask = pc.is_in(key, value_set=selected)
            subset = pa.Table.from_batches([batch]).filter(mask)
            if subset.num_rows:
                df = subset.to_pandas()
                df["split"] = split
                frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["series"] = df.store_id.astype(str) + ":" + df.product_id.astype(str)
    df["date"] = pd.to_datetime(df.dt, format="%Y-%m-%d")
    df = df.sort_values(["series", "date"]).reset_index(drop=True)
    if df.duplicated(["series", "date"]).any():
        raise ValueError("Duplicate store-product-date")
    if df.series.nunique() != n or not (df.groupby("series").size() == 97).all():
        raise ValueError("Expected exactly 97 rows per selected series")
    gaps = df.groupby("series").date.diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("Nonconsecutive dates")
    if df.groupby("series").city_id.nunique().max() != 1:
        raise ValueError("Inconsistent city metadata")
    sales24 = np.stack(df.pop("hours_sale").to_numpy()).astype(float)
    stock24 = np.stack(df.pop("hours_stock_status").to_numpy())
    if sales24.shape[1:] != (24,) or stock24.shape != sales24.shape:
        raise ValueError("Invalid hourly vector")
    if not np.isfinite(sales24).all() or (sales24 < 0).any() or not np.isin(stock24, [0, 1]).all():
        raise ValueError("Invalid sales or stock status")
    sales, unavailable = sales24[:, OPEN_SLICE], stock24[:, OPEN_SLICE].astype(bool)
    if not np.array_equal(unavailable.sum(axis=1), df.stock_hour6_22_cnt.to_numpy()):
        raise ValueError("Hourly status count differs from published window count")
    df["observed"] = sales.sum(axis=1)
    df["stockout_hours"] = unavailable.sum(axis=1)
    df["clean"] = df.stockout_hours.eq(0)
    return df, sales, unavailable
