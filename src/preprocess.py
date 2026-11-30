"""Preprocessing pipeline: merge Copernicus Marine currents with ERA5 wind data."""

from pathlib import Path
import glob
import numpy as np
import pandas as pd
import xarray as xr

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
TARGET_LAT = -5.75
TARGET_LON = -34.75


def load_copernicus(nc_path: Path) -> pd.DataFrame:
    """Load Copernicus NetCDF surface currents and select grid point nearest target."""
    ds = xr.open_dataset(nc_path)
    print(f"[Copernicus] Loaded: {nc_path.name}")
    print(f"[Copernicus] Grid latitudes: {ds.latitude.values}")
    print(f"[Copernicus] Grid longitudes: {ds.longitude.values}")

    # Select nearest grid cell to target coordinate
    point = ds.sel(latitude=TARGET_LAT, longitude=TARGET_LON, method="nearest")
    sel_lat = float(point.latitude.values)
    sel_lon = float(point.longitude.values)
    print(f"[Copernicus] Selected point: lat={sel_lat:.4f}, lon={sel_lon:.4f}")

    # Drop depth dimension if present (surface layer)
    if "depth" in point.dims:
        point = point.isel(depth=0)

    df = point[["utotal", "vtotal"]].to_dataframe().reset_index()
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)
    df = df[["time", "utotal", "vtotal"]].sort_values("time").drop_duplicates("time")

    nan_counts = df[["utotal", "vtotal"]].isna().sum().to_dict()
    print(f"[Copernicus] Rows={len(df)} | Range: {df['time'].min()} -> {df['time'].max()} | NaNs={nan_counts}")
    return df


def load_era5(csv_path: Path) -> pd.DataFrame:
    """Load ERA5 hourly time-series CSV."""
    df = pd.read_csv(csv_path)
    print(f"[ERA5] Loaded: {csv_path.name}")
    df["time"] = pd.to_datetime(df["valid_time"], utc=True).dt.tz_localize(None)
    cols = ["time", "u10", "v10", "msl", "sst"]
    df = df[cols].sort_values("time").drop_duplicates("time")

    nan_counts = df[["u10", "v10", "msl", "sst"]].isna().sum().to_dict()
    print(f"[ERA5] Rows={len(df)} | Range: {df['time'].min()} -> {df['time'].max()} | NaNs={nan_counts}")
    return df


def build_merged_dataset() -> Path:
    """Merge Copernicus and ERA5 datasets on hourly UTC timestamps and save to CSV."""
    nc_files = sorted(glob.glob(str(RAW_DIR / "*.nc")))
    csv_files = sorted(glob.glob(str(RAW_DIR / "*era5*.csv")))

    if not nc_files:
        raise FileNotFoundError(f"No .nc file found in {RAW_DIR}")
    if not csv_files:
        raise FileNotFoundError(f"No ERA5 .csv file found in {RAW_DIR}")

    df_cmems = load_copernicus(Path(nc_files[0]))
    df_era5 = load_era5(Path(csv_files[0]))

    merged = pd.merge(df_cmems, df_era5, on="time", how="inner").sort_values("time").reset_index(drop=True)

    # Verify continuous 1-hour grid without gaps
    full_range = pd.date_range(merged["time"].min(), merged["time"].max(), freq="1h")
    if len(full_range) != len(merged):
        print(f"[Warn] Missing {len(full_range) - len(merged)} hourly timestamps; reindexing and interpolating.")
        merged = merged.set_index("time").reindex(full_range).interpolate(method="time").reset_index()
        merged = merged.rename(columns={"index": "time"})

    if merged.isna().any().any():
        merged = merged.interpolate(method="linear").bfill().ffill()

    # Derived physical quantities for exploratory analysis
    merged["speed"] = np.sqrt(merged["utotal"] ** 2 + merged["vtotal"] ** 2)
    merged["wind_speed"] = np.sqrt(merged["u10"] ** 2 + merged["v10"] ** 2)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "merged_rn_2023_2026.csv"
    merged.to_csv(out_path, index=False)

    n = len(merged)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    print(f"\n[Merged] Saved {n} hourly rows to {out_path}")
    print(f"[Split] Train: {n_train}h ({merged['time'].iloc[0]} -> {merged['time'].iloc[n_train - 1]})")
    print(f"[Split] Val:   {n_val}h ({merged['time'].iloc[n_train]} -> {merged['time'].iloc[n_train + n_val - 1]})")
    print(f"[Split] Test:  {n - n_train - n_val}h ({merged['time'].iloc[n_train + n_val]} -> {merged['time'].iloc[-1]})")
    return out_path


if __name__ == "__main__":
    build_merged_dataset()
