"""Download and filter real AIS ship-traffic data from MarineCadastre.

Source: https://hub.marinecadastre.gov/  (NOAA Office for Coastal Management)
The 2018 archive is served as national daily zipped CSVs at:
    https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2018/AIS_2018_MM_DD.zip

Each national file is ~90 MB zipped. We stream-filter it down to the
Southern California area of operation used in the paper and concatenate a
handful of days into a single small CSV (data/ais_socal.csv).

Usage:
    python download_ais.py                # default: 5 days of Jan 2018
    python download_ais.py 2018 1 1 1 5   # year month start_day end_day
"""
from __future__ import annotations

import io
import os
import ssl
import sys
import urllib.request
import zipfile

import pandas as pd

from config import AO, PATHS

BASE_URL = "https://coast.noaa.gov/htdata/CMSP/AISDataHandler"
USE_COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "VesselType"]


def _ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    # NOAA's chain occasionally fails strict verification on Windows; the data
    # is public and integrity is not security-critical for this demo.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def download_day(year: int, month: int, day: int) -> bytes:
    url = f"{BASE_URL}/{year}/AIS_{year}_{month:02d}_{day:02d}.zip"
    print(f"  downloading {url} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120, context=_ssl_ctx()) as r:
        return r.read()


def filter_day(zip_bytes: bytes) -> pd.DataFrame:
    """Extract the CSV from the zip and keep only rows inside the AO bbox."""
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
    frames = []
    with zf.open(csv_name) as fh:
        for chunk in pd.read_csv(fh, usecols=USE_COLS, chunksize=500_000):
            m = (
                (chunk.LAT >= AO.lat_min) & (chunk.LAT <= AO.lat_max)
                & (chunk.LON >= AO.lon_min) & (chunk.LON <= AO.lon_max)
            )
            sub = chunk.loc[m]
            if len(sub):
                frames.append(sub)
    if not frames:
        return pd.DataFrame(columns=USE_COLS)
    return pd.concat(frames, ignore_index=True)


def build_dataset(year=2018, month=1, start_day=1, end_day=5) -> pd.DataFrame:
    os.makedirs(PATHS.data_dir, exist_ok=True)
    all_frames = []
    for day in range(start_day, end_day + 1):
        try:
            raw = download_day(year, month, day)
            df = filter_day(raw)
            print(f"  {year}-{month:02d}-{day:02d}: {len(df):,} AIS rows in AO")
            all_frames.append(df)
        except Exception as exc:  # noqa: BLE001 - keep going on a bad day
            print(f"  WARNING: {year}-{month:02d}-{day:02d} failed: {exc!r}")
    if not all_frames:
        raise RuntimeError("No AIS data could be downloaded.")
    out = pd.concat(all_frames, ignore_index=True)
    out.to_csv(PATHS.ais_csv, index=False)
    print(f"Saved {len(out):,} rows -> {PATHS.ais_csv}")
    return out


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    build_dataset(*args) if args else build_dataset()
