from __future__ import annotations
import re
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

pheno_metrics = ("sos", "pos", "eos")

##CONFIGURATION AND PATHS

#configuration and paths
required_config = {
    "site": ["name", "phenocam_site", "phenocam_roi", "lat", "lon"],
    "period": ["start_year", "end_year", "season_start", "season_end"],
    "hls": ["version", "aoi_size_pixels", "fmask_bits", "min_valid_fraction"],
    "smap": ["short_name", "version", "snow_mass_threshold", "early_window", "summer_window"],
    "phenology": ["threshold"],
    "paths": ["data_dir", "output_dir"],
}

#read a YAML configuration file and check that all required keys are present
def load_config(path: str | Path) -> dict:
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)

    missing = [
        f"{section}.{key}"
        for section, keys in required_config.items()
        for key in keys
        if key not in cfg.get(section, {})
    ]
    if missing:
        raise KeyError(f"Config {path} is missing: {', '.join(missing)}")
    if cfg["hls"]["aoi_size_pixels"] % 2 == 0:
        raise ValueError("hls.aoi_size_pixels must be odd (1, 3, 5, ...)")
    return cfg

#return and create the data/output folders for the given site
def get_paths(cfg: dict, root: str | Path = ".") -> dict[str, Path]:
    root = Path(root)
    site = cfg["site"]["name"]
    paths = {
        "hls_raw": root / cfg["paths"]["data_dir"] / site / "hls",
        "phenocam_raw": root / cfg["paths"]["data_dir"] / site /
    "phenocam",
        "smap_raw": root / cfg["paths"]["data_dir"] / site / "smap",
        "output": root / cfg["paths"]["output_dir"] / site,
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths

#list of years in the study period
def years(cfg: dict) -> list[int]:
    return list(range(cfg["period"]["start_year"], cfg["period"]["end_year"] + 1))

#small (lon_min, lat_min, lon_max, lat_max) box around the AOI center for granule searches
def search_bbox(cfg: dict, buffer_deg: float = 0.01) -> tuple[float, float, float, float]:
    lat, lon = cfg["site"]["lat"], cfg["site"]["lon"]
    return (lon - buffer_deg, lat - buffer_deg, lon + buffer_deg, lat + buffer_deg)

#(start, end) date strings for one year's search window
def season_temporal(cfg: dict, year: int) -> tuple[str, str]:
    return (f"{year}-{cfg['period']['season_start']}", f"{year}-{cfg['period']['season_end']}")

##HLS: SEARCH, DOWNLOAD, FMASK, GCC, AOI AVERAGING

hls_products = ["HLSL30", "HLSS30"]
#blue/green/red band names are the same in HLSL30 and HLSS30, so GCC uses one set
hls_bands = ("B02", "B03", "B04", "Fmask")
hls_fill = -9999

#fmask v2.0 bit positions. bits 6-7 = aerosol level (not used)
#this comes from the HLS Product User Guide Table 9
fmask_bits = {"cirrus": 0, "cloud": 1, "adjacent": 2, "shadow": 3, "snow_ice": 4, "water": 5}
fmask_fill = 255

#e.g. HLS.L30.T04WEB.2021180T222543.v2.0.B03.tif
hls_name_re = re.compile(
    r"HLS\.(?P<sensor>[LS]30)\.T(?P<tile>\w{5})\.(?P<datetime>\d{7}T\d{6})\.v(?P<version>[\d.]+)\.(?P<band>\w+)\.tif$"
)

#search NASA (using earthaccess) for HLSL30 + HLSS30 granules over the area of interest, one season per year
def search_hls(cfg: dict) -> list:
    import earthaccess
    earthaccess.login()
    granules = []
    for product in hls_products:
        for year in years(cfg):
            granules += earthaccess.search_data(
                short_name=product,
                version=cfg["hls"]["version"],
                bounding_box=search_bbox(cfg),
                temporal=season_temporal(cfg, year),
                cloud_cover=(0,
cfg["hls"].get("max_scene_cloud_cover", 100)),
            )
    print(f"Found {len(granules)} HLS granules")
    return granules

#keep only band files we need (RGB + Fmask) from each granule's download links
def hls_band_urls(granules: list, bands: tuple[str, ...] = hls_bands) -> list[str]:
    urls = []
    for g in granules:
        for url in g.data_links():
            m = hls_name_re.search(url.rsplit("/", 1)[-1])
            if m and m["band"] in bands:
                urls.append(url)
    return urls

#download RGB and Fmask COGs for each granule and skip files already on disk
def download_hls(granules: list, cfg: dict, root: str | Path = ".") -> Path:
    import earthaccess

    out_dir = get_paths(cfg, root)["hls_raw"]
    urls = hls_band_urls(granules)
    todo = [u for u in urls if not (out_dir / u.rsplit("/", 1)[-1]).exists()]
    print(f"{len(urls) - len(todo)} files already downloaded, {len(todo)} to download")
    if todo:
        earthaccess.download(todo, local_path=str(out_dir))
    return out_dir

#index local HLS files into one row per granule, with a column per band path. Granules missing any of four bands are dropped
def group_hls_files(hls_dir: str | Path) -> pd.DataFrame:
    records = []
    for f in Path(hls_dir).glob("HLS.*.tif"):
        m = hls_name_re.search(f.name)
        if m:
            records.append({**m.groupdict(), "path": f})
    if not records:
        raise FileNotFoundError(f"No HLS files found in {hls_dir}")

    df = pd.DataFrame(records)
    wide = df.pivot_table(
        index=["sensor", "tile", "datetime"],
        columns="band",
        values="path",
        aggfunc="first",
    ).reset_index()
    wide = wide.dropna(subset=list(hls_bands))
    wide["date"] = pd.to_datetime(wide["datetime"].str[:7], format="%Y%j")
    return wide.sort_values("date").reset_index(drop=True)

#true where any selected Fmask bit is set or where Fmask is fill (255)
def fmask_bad(fmask: np.ndarray, bits: list[str]) -> np.ndarray:
    flag = 0
    for name in bits:
        flag |= 1 << fmask_bits[name]
    fmask = np.asarray(fmask).astype(np.uint8)
    return ((fmask & flag) != 0) | (fmask == fmask_fill)

#green chromatic coordinate: g/(r+g+b)
#pixels with fill or non-positive reflectance return NaN
#0.0001 HLS scale factor cancels in the ratio so raw digital numbers can be used directly
def compute_gcc(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    r, g, b = (np.asarray(x, dtype="float64") for x in (red, green, blue))
    valid = (r > 0) & (g > 0) & (b > 0)
    gcc = np.full(r.shape, np.nan)
    gcc[valid] = g[valid] / (r[valid] + g[valid] + b[valid])
    return gcc

#read a size x size pixel window centered on (lat, lon) from a raster
#returns None if the window falls partly outside the tile
def read_aoi_window(path: str | Path, lat: float, lon: float, size: int) -> np.ndarray | None:
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(lon, lat)
        row, col = src.index(x, y)
        half = size // 2
        if row - half < 0 or col - half < 0 or row + half >= src.height or col + half >= src.width:
            return None
        return src.read(1, window=Window(col - half, row - half, size, size))

#Fmask, compute GCC, and summarize one granule over the AOI
#'paths' map band name -> file path (one row of group_hls_files())
def hls_aoi_stats(paths: dict, cfg: dict, aoi_size: int | None = None) -> dict | None:
    size = aoi_size or cfg["hls"]["aoi_size_pixels"]
    lat, lon = cfg["site"]["lat"], cfg["site"]["lon"]

    arrays = {b: read_aoi_window(paths[b], lat, lon, size) for b in hls_bands}
    if any(a is None for a in arrays.values()):
        return None

    gcc = compute_gcc(arrays["B04"], arrays["B03"], arrays["B02"])
    gcc[fmask_bad(arrays["Fmask"], cfg["hls"]["fmask_bits"])] = np.nan

    n_total = gcc.size
    n_valid = int(np.isfinite(gcc).sum())
    return {
        "gcc_mean": float(np.nanmean(gcc)) if n_valid else np.nan,
        "gcc_std": float(np.nanstd(gcc)) if n_valid else np.nan,
        "n_valid": n_valid,
        "n_total": n_total,
        "valid_fraction": n_valid / n_total,
    }

#one row per HLS granule with AOI-mean GCC and the valid-pixel center (quality flag)
#keeps all granules, including fully masked ones, so you can see what was dropped
#run with aoi_sizee=1, 3, 5 for AOI sensitivity test
def hls_gcc_timeseries(cfg: dict, root: str | Path = ".", aoi_size: int | None = None) -> pd.DataFrame:
    size = aoi_size or cfg["hls"]["aoi_size_pixels"]
    files = group_hls_files(get_paths(cfg, root)["hls_raw"])

    rows = []
    for _, f in files.iterrows():
        stats = hls_aoi_stats({b: f[b] for b in hls_bands}, cfg, aoi_size=size)
        if stats is None: #AOI on the tile edge
            continue
        rows.append({"date": f["date"], "sensor": f["sensor"], "tile": f["tile"], **stats})

    df = pd.DataFrame(rows)
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    df["aoi_size"] = size
    return df

#drop individual HLS scenes listed in cfg["hls"]["exclude_scenes"] (e.g. contamination missed by Fmask)
#each entry is "<sensor> <YYYY-MM-DD>", e.g. "L30 2022-07-02"; with no list, nothing is dropped
def drop_excluded_scenes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    excl = cfg.get("qc", {}).get("exclude_hls_scenes", []) or []
    keys = df["sensor"] + " " + pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    dropped = df[keys.isin(excl)]
    if len(dropped):
        print(f"Excluded {len(dropped)} HLS scenes listed in config: {', '.join(keys[keys.isin(excl)])}")
    return df[~keys.isin(excl)].reset_index(drop=True)

#drop poorly observed granules then combine same-day observations (overlapping tiles, or L30 + S30 on same day) with valid pixel-weighted mean
def hls_daily(df: pd.DataFrame, min_valid_fraction: float) -> pd.DataFrame:
    good = df[df["valid_fraction"] >= min_valid_fraction].copy()
    good["w"] = good["gcc_mean"] * good["n_valid"]
    daily = good.groupby("date").agg(
        w=("w", "sum"),
        n_valid=("n_valid", "sum"),
        n_obs=("gcc_mean", "size"),
        sensors=("sensor", lambda s: "+".join(sorted(set(s)))),
    )
    daily["gcc"] = daily["w"] / daily["n_valid"]
    daily = daily.drop(columns="w").reset_index()
    daily["year"] = daily["date"].dt.year
    daily["doy"] = daily["date"].dt.dayofyear
    return daily

#GDAL settings for reading HLS files directly from NASA servers (uses your ~/.netrc login)
gdal_env = dict(
    GDAL_HTTP_COOKIEFILE=str(Path.home() / "cookies.txt"),
    GDAL_HTTP_COOKIEJAR=str(Path.home() / "cookies.txt"),
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS="TIF",
    GDAL_HTTP_MAX_RETRY="10",
    GDAL_HTTP_RETRY_DELAY="0.5",
)

#same as hls_gcc_timeseries, but streams only the AOI window from each file instead of downloading full tiles
#saves the result to outputs/<site>/hls_gcc_aoi<size>.csv so the notebook can load it without re-reading
def hls_gcc_timeseries_stream(cfg: dict, granules: list, root: str | Path = ".", aoi_size: int | None = None) -> pd.DataFrame:
    import rasterio

    size = aoi_size or cfg["hls"]["aoi_size_pixels"]
    records = []
    for u in hls_band_urls(granules):
        m = hls_name_re.search(u.rsplit("/", 1)[-1])
        records.append({**m.groupdict(), "path": u})
    files = pd.DataFrame(records).pivot_table(
        index=["sensor", "tile", "datetime"], columns="band", values="path", aggfunc="first"
    ).reset_index().dropna(subset=list(hls_bands))
    files["date"] = pd.to_datetime(files["datetime"].str[:7], format="%Y%j")

    rows = []
    with rasterio.Env(**gdal_env):
        for n, (_, f) in enumerate(files.iterrows(), start=1):
            try:
                stats = hls_aoi_stats({b: f[b] for b in hls_bands}, cfg, aoi_size=size)
            except rasterio.errors.RasterioIOError as e:
                print(f"  skipped {f['sensor']} {f['datetime']}: {e}")
                continue
            if stats is not None:
                rows.append({"date": f["date"], "sensor": f["sensor"], "tile": f["tile"], **stats})
            if n % 25 == 0:
                print(f"  {n}/{len(files)} granules")

    df = pd.DataFrame(rows)
    df["year"] = df["date"].dt.year
    df["doy"] = df["date"].dt.dayofyear
    df["aoi_size"] = size
    df.to_csv(get_paths(cfg, root)["output"] / f"hls_gcc_aoi{size}.csv", index=False)
    return df

#load the streamed HLS results saved by hls_gcc_timeseries_stream
def load_hls_cache(cfg: dict, root: str | Path = ".", aoi_size: int | None = None) -> pd.DataFrame:
    size = aoi_size or cfg["hls"]["aoi_size_pixels"]
    return pd.read_csv(get_paths(cfg, root)["output"] / f"hls_gcc_aoi{size}.csv", parse_dates=["date"])

#PHENOCAM 1-DAY GCC SUMMARY

#download once and read PhenoCam 1-day ROI summary restricted to the study years
#returns date, year, doy, gcc_90 (plus smooth_gcc_90 / image_count if present)
phenocam_url = "https://phenocam.nau.edu/data/archive/{site}/ROI/{site}_{roi}_1day.csv"

def load_phenocam_gcc(cfg: dict, root: str | Path = ".", refresh: bool = False) -> pd.DataFrame:
    site, roi = cfg["site"]["phenocam_site"], cfg["site"]["phenocam_roi"]
    url = phenocam_url.format(site=site, roi=roi)
    cache = get_paths(cfg, root)["phenocam_raw"] / url.rsplit("/", 1)[-1]

    if refresh or not cache.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, cache)

    df = pd.read_csv(cache, comment="#", parse_dates=["date"])
    keep = [c for c in ("date", "year", "doy", "image_count", "gcc_90", "smooth_gcc_90") if c in df]
    df = df[keep]
    df = df[df["year"].isin(years(cfg))]
    #restrict to the same seasonal window as the HLS search
    month_day = df["date"].dt.strftime("%m-%d")
    in_season = (month_day >= cfg["period"]["season_start"]) & (month_day <= cfg["period"]["season_end"])
    return df[in_season].reset_index(drop=True)

#SMAP L4 SEARCH, POINT EXTRACTION, DAILY AGGREGATION

#search for SMAP L4 3-hourly granules covering the AOI, one per year
smap_vars = ("sm_surface", "sm_rootzone", "snow_mass", "soil_temp_layer1")
smap_fill = -9999.0
smap_time_re = re.compile(r"_(\d{8}T\d{6})_")

def search_smap(cfg: dict) -> list:
    import earthaccess

    earthaccess.login()
    granules = []
    for year in years(cfg):
        granules += earthaccess.search_data(
            short_name=cfg["smap"]["short_name"],
            version=cfg["smap"]["version"],
            bounding_box=search_bbox(cfg),
            temporal=season_temporal(cfg, year),
        )
    print(f"Found {len(granules)} SMAP granules")
    return granules

#row/col of 9km EASE-Grid 2.0 cell containing (lat, lon)
#global EASE2 grid is cylindrical so lat is constant along rows and long along columns
#reading one row/col avoids loading 2-D arrays
def smap_cell_index(h5, lat: float, lon: float) -> tuple[int, int]:
    lats = h5["cell_lat"][:, 0]
    lons = h5["cell_lon"][0, :]
    return int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())

#SMAP L4 3-hourly files are time-stamped 01:30, 04:30, ..., 22:30 UTC
smap_slots = ["013000", "043000", "073000", "103000", "133000", "163000", "193000", "223000"]

#UTC time slot nearest local solar noon at this longitude (solar noon in UTC is about 12 - lon/15 hours)
def smap_solar_noon_slot(lon: float) -> str:
    noon = (12 - lon / 15) % 24
    slot_hours = [1.5 + 3 * i for i in range(8)]
    dist = [min(abs(h - noon), 24 - abs(h - noon)) for h in slot_hours]
    return smap_slots[int(np.argmin(dist))]

#keep only SMAP granules in cfg["smap"]["months"]; with snapshot = solar_noon, keep one file per day
def subset_smap_granules(granules: list, cfg: dict) -> list:
    months = {f"{m:02d}" for m in cfg["smap"].get("months", range(1, 13))}
    slot = smap_solar_noon_slot(cfg["site"]["lon"]) if cfg["smap"].get("snapshot", "all") == "solar_noon" else None
    keep = []
    for g in granules:
        t = smap_time_re.search(g["umm"]["GranuleUR"])[1]   #YYYYMMDDTHHMMSS
        if t[4:6] in months and (slot is None or t.endswith(slot)):
            keep.append(g)
    print(f"Kept {len(keep)} of {len(granules)} SMAP granules (months {sorted(months)}, slot {slot or 'all'})")
    return keep

#stream each SMAP L4 file and read only the AOI's 9km cell (no full downloads; each file is ~140MB)
#results are appended to a cache CSV after every batch, so an interrupted run resumes where it stopped
def extract_smap_point(cfg: dict, granules: list, root: str | Path = ".", batch_size: int = 50) -> pd.DataFrame:

    import earthaccess
    import h5py

    cache = get_paths(cfg, root)["smap_raw"] / "smap_l4_3hourly.csv"
    done = set(pd.read_csv(cache)["granule"]) if cache.exists() else set()
    todo = [g for g in granules if g["umm"]["GranuleUR"] not in done]
    print(f"{len(done)} SMAP granules cached, {len(todo)} to extract")

    lat, lon = cfg["site"]["lat"], cfg["site"]["lon"]
    idx = None
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        rows = []
        for g, fobj in zip(batch, earthaccess.open(batch)):
            name = g["umm"]["GranuleUR"]
            try:
                with h5py.File(fobj, "r") as h5:
                    if idx is None:
                        idx = smap_cell_index(h5, lat, lon)
                        print(
                            f"SMAP cell row={idx[0]}, col={idx[1]}, center "
                            f"({h5['cell_lat'][idx]:.3f}, {h5['cell_lon'][idx]:.3f})"
                        )
                    geo = h5["Geophysical_Data"]
                    row = {"granule": name, "time": pd.to_datetime(smap_time_re.search(name)[1])}
                    for var in smap_vars:
                        row[var] = float(geo[var][idx]) if var in geo else np.nan
            except OSError as e:
                print(f"  skipped {name}: {e}")
                continue
            rows.append(row)
        if rows:
            pd.DataFrame(rows).to_csv(cache, mode="a", header=not cache.exists(), index=False)
        print(f"  extracted {min(start + batch_size, len(todo))}/{len(todo)}")

    df = pd.read_csv(cache, parse_dates=["time"])
    df[list(smap_vars)] = df[list(smap_vars)].where(df[list(smap_vars)] != smap_fill)
    return df.sort_values("time").reset_index(drop=True)

#load the cached SMAP extraction CSV, converting fill values (-9999) to NaN
def load_smap_cache(cfg: dict, root: str | Path = ".") -> pd.DataFrame:
    df = pd.read_csv(get_paths(cfg, root)["smap_raw"] / "smap_l4_3hourly.csv", parse_dates=["time"])
    df[list(smap_vars)] = df[list(smap_vars)].where(df[list(smap_vars)] != smap_fill)
    return df.sort_values("time").reset_index(drop=True)

#aggregate 3-hourly SMAP to daily means and flag snow-free days
def smap_daily(df: pd.DataFrame, snow_mass_threshold: float) -> pd.DataFrame:
    daily = df.set_index("time")[list(smap_vars)].resample("D").mean().dropna(how="all").reset_index()
    daily = daily.rename(columns={"time": "date"})
    daily["year"] = daily["date"].dt.year
    daily["doy"] = daily["date"].dt.dayofyear
    daily["snow_free"] = daily["snow_mass"] < snow_mass_threshold
    return daily 

#PHENOLOGICAL MARKERS (SOS/POS/EOS)

#same method for both sources (HLS and PhenoCam):
    #1. smooth_season(): put one season on a daily grid and smooth or fit it
        #savgol: linear interpolation to daily then Savitzky-Golay filter
        #double_logistic: fit a double-logistic curve (Beck et al. 2006)
    #2. threshold_dates(): amplitude threshold (White et al. 1997; Bolton et al. 2020)
        #POS = day of smoothed maximum
        #SOS = day of rising limb crosses base_spring + threshold * (peak - base_spring)
        #EOS = day falling limb crosses base_fall + threshold * (peak - base_fall)

PHENO_DEFAULTS = {"method": "savgol", "smooth_window": 21, "polyorder": 2, "min_obs": 5}
SPRING_BASELINES = ("pooled", "per_year")

#drop NaNs, sort by doy, and average duplicate days
def _clean_season(doy, values) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(np.asarray(values, dtype=float), index=np.asarray(doy, dtype=float))
    s = s[np.isfinite(s.values)].groupby(level=0).mean().sort_index()
    return s.index.to_numpy(), s.to_numpy()

#double-logistic seasonal curve: rises around t1 (rate k1), falls around t2 (rate k2)
def double_logistic(t, vmin, vmax, k1, t1, k2, t2):
    return vmin + (vmax - vmin) * (1 / (1 + np.exp(-k1 * (t - t1))) - 1 / (1 + np.exp(-k2 * (t - t2))))

#put one season of GCC on a daily grid (first to last observation) and smooth or fit it
#returns (daily_doy, smoothed_values). both are empty if there are fewer than min_obs points
def smooth_season(
    doy,
    values,
    method: str = "savgol",
    smooth_window: int = 21,
    polyorder: int = 2,
    min_obs: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    x, y = _clean_season(doy, values)
    if len(x) < min_obs:
        return np.array([]), np.array([])

    grid = np.arange(np.ceil(x[0]), np.floor(x[-1]) + 1)

    if method == "savgol":
        from scipy.signal import savgol_filter

        daily = np.interp(grid, x, y)
        window = min(smooth_window, len(grid) if len(grid) % 2 else len(grid) - 1)
        if window <= polyorder:
            return grid, daily
        return grid, savgol_filter(daily, window, polyorder)

    if method == "double_logistic":
        from scipy.optimize import curve_fit

        ipk = int(np.argmax(y))
        p0 = [
            np.min(y), np.max(y),
            0.1, (x[0] + x[ipk]) / 2,
            0.1, (x[ipk] + x[-1]) / 2,
        ]
        bounds = (
            [0, 0, 0.005, x[0], 0.005, x[0]],
            [1, 1, 1.0, x[-1], 1.0, x[-1]],
        )
        try:
            params, _ = curve_fit(double_logistic, x, y, p0=p0, bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError):
            return grid, np.full(grid.shape, np.nan)
        return grid, double_logistic(grid, *params)

    raise ValueError(f"Unknown smoothing method: {method!r} (use 'savgol' or 'double_logistic')") 

#linear interpolation of day where the curve crosses 'level' between two days
def _crossing(x0, x1, y0, y1, level) -> float:
    if y1 == y0:
        return float(x0)
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))

#apply amplitude threshold to smoothed daily curve
#returns SOS, POS, EOS and diagnostics
#spring_base / fall_base: fixed baselines pooled across years; None = this season's own minimum
#a marker is NaN when it was not observed:
    #POS is NaN if the peak is the first or last day of the series (curve still rising or already falling)
    #SOS is NaN if the curve never drops below the spring threshold before the peak
    #EOS is NaN if the curve never drops below the fall threshold after the peak
def threshold_dates(grid: np.ndarray, smooth: np.ndarray, threshold: float = 0.5,
                    spring_base: float | None = None, fall_base: float | None = None,
                    edge_days: int = 0) -> dict:
    out = {"sos": np.nan, "pos": np.nan, "eos": np.nan, "peak_gcc": np.nan, "amplitude": np.nan}
    if len(smooth) == 0 or not np.isfinite(smooth).any():
        return out

    ipk = int(np.nanargmax(smooth))
    peak = smooth[ipk]
    out["peak_gcc"] = float(peak)
    #a peak at, or within edge_days of, either end of the series was not observed
    peak_at_start = ipk == 0 or grid[ipk] - grid[0] <= edge_days
    peak_at_end = ipk == len(smooth) - 1 or grid[-1] - grid[ipk] <= edge_days
    if not (peak_at_start or peak_at_end):
        out["pos"] = float(grid[ipk])

    #rising limb: last day below the spring threshold before the peak
    spring = smooth[: ipk + 1]
    base_s = np.nanmin(spring) if spring_base is None else min(spring_base, np.nanmin(spring))
    level_s = base_s + threshold * (peak - base_s)
    below = np.where(spring < level_s)[0]
    if len(below) and not peak_at_start:
        i = below[-1]
        out["sos"] = _crossing(grid[i], grid[i + 1], smooth[i], smooth[i + 1], level_s)

    #falling limb: first day below the fall threshold after the peak
    fall = smooth[ipk:]
    base_f = np.nanmin(fall) if fall_base is None else min(fall_base, np.nanmin(fall))
    level_f = base_f + threshold * (peak - base_f)
    below = np.where(fall < level_f)[0]
    if len(below) and not peak_at_end:
        j = ipk + below[0]
        out["eos"] = _crossing(grid[j - 1], grid[j], smooth[j - 1], smooth[j], level_f)

    out["amplitude"] = float(peak - min(base_s, base_f))
    return out

#SOS, POS, EOS (day of year) for one season of GCC
#smooth_kwargs go to smooth_season(): method, smooth_window, polyorder, min_obs
#returns peak_gcc, amplitude, first/last observed day, and n_obs so weak or poorly sampled seasons can be flagged
def extract_phenology_dates(doy, values, threshold: float = 0.5, spring_base: float | None = None,
                            fall_base: float | None = None, **smooth_kwargs) -> dict:
    grid, smooth = smooth_season(doy, values, **smooth_kwargs)
    #Savitzky-Golay values within half a window of the series ends are one-sided fits, so a peak there is not trusted
    edge_days = smooth_kwargs.get("smooth_window", 21) // 2 if smooth_kwargs.get("method", "savgol") == "savgol" else 0
    dates = threshold_dates(grid, smooth, threshold, spring_base, fall_base, edge_days)
    dates["first_doy"] = float(grid[0]) if len(grid) else np.nan
    dates["last_doy"] = float(grid[-1]) if len(grid) else np.nan
    dates["n_obs"] = int(np.isfinite(np.asarray(values, dtype=float)).sum())
    return dates

#median across years of each season's smoothed minimum before the peak (spring) and after it (fall)
#a year only contributes a fall minimum if its peak is not the last day (otherwise the decline was not observed)
def pooled_baselines(df: pd.DataFrame, value_col: str, **smooth_kwargs) -> tuple[float, float]:
    spring_mins, fall_mins = [], []
    for _, g in df.groupby("year"):
        grid, smooth = smooth_season(g["doy"].to_numpy(), g[value_col].to_numpy(), **smooth_kwargs)
        if len(smooth) == 0 or not np.isfinite(smooth).any():
            continue
        ipk = int(np.nanargmax(smooth))
        spring_mins.append(np.nanmin(smooth[: ipk + 1]))
        if ipk < len(smooth) - 1:
            fall_mins.append(np.nanmin(smooth[ipk:]))
    spring = float(np.median(spring_mins)) if spring_mins else np.nan
    fall = float(np.median(fall_mins)) if fall_mins else np.nan
    return spring, fall

def _pheno_settings(cfg: dict) -> tuple[float, dict]:
    p = cfg["phenology"]
    return p["threshold"], {k: p.get(k, v) for k, v in PHENO_DEFAULTS.items()}

#apply extract_phenology_dates() to each year, returns one row per year
#phenology.spring_baseline = "pooled" pools both the spring and fall baselines across years
def phenology_table(df: pd.DataFrame, value_col: str, cfg: dict, source: str) -> pd.DataFrame:
    threshold, kwargs = _pheno_settings(cfg)
    mode = cfg["phenology"].get("spring_baseline", "pooled")
    if mode not in SPRING_BASELINES:
        raise ValueError(f"phenology.spring_baseline must be one of {SPRING_BASELINES}")
    spring_base, fall_base = pooled_baselines(df, value_col, **kwargs) if mode == "pooled" else (None, None)
    spring_base = None if spring_base is not None and np.isnan(spring_base) else spring_base
    fall_base = None if fall_base is not None and np.isnan(fall_base) else fall_base
    rows = []
    for year, g in df.groupby("year"):
        dates = extract_phenology_dates(g["doy"].to_numpy(), g[value_col].to_numpy(), threshold,
                                        spring_base, fall_base, **kwargs)
        rows.append({"year": year, "source": source, **dates})
    out = pd.DataFrame(rows)
    out["season_length"] = out["eos"] - out["sos"]
    return out

#long table (year, doy, smoothed, smoothed_norm, source) of the curves the dates came fromt for plotting paired HLS/PhenoCam seasons
#smoothed_norm is scaled 0-1 within each year
def smoothed_curves(df: pd.DataFrame, value_col: str, cfg: dict, source: str) -> pd.DataFrame:
    _, kwargs = _pheno_settings(cfg)
    parts = []
    for year, g in df.groupby("year"):
        grid, smooth = smooth_season(g["doy"].to_numpy(), g[value_col].to_numpy(), **kwargs)
        if len(grid) == 0:
            continue
        lo, hi = np.nanmin(smooth), np.nanmax(smooth)
        norm = (smooth - lo) / (hi - lo) if hi > lo else np.full(smooth.shape, np.nan)
        parts.append(pd.DataFrame({"year": year, "doy": grid, "smoothed": smooth, "smoothed_norm": norm}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["year", "doy", "smoothed", "smoothed_norm"]
    )
    out["source"] = source
    return out

#VALIDATION STATISTICS (HLS - PHENOCAM)

#pair HLS and PhenoCam markers by year
#diff_* = HLS - PhenoCam (days)
def compare_phenology(hls: pd.DataFrame, phenocam: pd.DataFrame) -> pd.DataFrame:
    m = hls.merge(phenocam, on="year", suffixes=("_hls", "_pc"))
    for k in pheno_metrics:
        m[f"diff_{k}"] = m[f"{k}_hls"] - m[f"{k}_pc"]
    cols = ["year"] + [f"{k}_{s}" for k in pheno_metrics for s in ("hls", "pc")] + [f"diff_{k}" for k in pheno_metrics]
    return m[cols]

#mean bias, MAE, and RMSE (days) for SOS, POS, EOS across years
def agreement_stats(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in pheno_metrics:
        d = comparison[f"diff_{k}"].dropna()
        rows.append({
            "metric": k.upper(),
            "n_years": len(d),
            "bias": d.mean(),
            "mae": d.abs().mean(),
            "rmse": float(np.sqrt((d**2).mean())) if len(d) else np.nan,
        })
    return pd.DataFrame(rows)

#SMAP moisture metrics versus phenology

def _window_mean(daily: pd.DataFrame, year: int, window: list[str], col: str) -> float:
    start, end = (pd.Timestamp(f"{year}-{d}") for d in window)
    sel = daily[(daily["date"] >= start) & (daily["date"] <= end) & daily["snow_free"]]
    return sel[col].mean()

#per-year landscape moisture metrics from snow-free SMAP record:
#snow-off DOY, early-season and June-August mean surface / root-zone moisture
def smap_season_metrics(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    s = cfg["smap"]
    rows = []
    for year, g in daily.groupby("year"):
        snow_free = g.loc[g["snow_free"], "doy"]
        row = {"year": year, "snow_off_doy": snow_free.min() if len(snow_free) else np.nan}
        for layer in ("sm_surface", "sm_rootzone"):
            row[f"{layer}_early"] = _window_mean(daily, year, s["early_window"], layer)
            row[f"{layer}_summer"] = _window_mean(daily, year, s["summer_window"], layer)
        rows.append(row)
    return pd.DataFrame(rows)

#spearman correlations between SMAP metrics and SOS / EOS / season length
#with n = 5 years these are descriptive only; n is reported with each value
def moisture_phenology_correlations(moisture: pd.DataFrame, pheno: pd.DataFrame) -> pd.DataFrame:
    m = moisture.merge(pheno, on="year")
    targets = ["sos", "eos", "season_length"]
    predictors = [c for c in moisture.columns if c != "year"]
    rows = []
    for p in predictors:
        for t in targets:
            pair = m[[p, t]].dropna()
            rows.append({
                "moisture_metric": p,
                "phenology_metric": t,
                "n": len(pair),
                "spearman_r": pair[p].corr(pair[t], method="spearman") if len(pair) > 2 else np.nan,
            })
    return pd.DataFrame(rows)


