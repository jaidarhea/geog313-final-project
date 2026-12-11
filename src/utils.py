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
    return df[df["year"].isin(years(cfg))].reset_index(drop=True)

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

#stream each SMAP L4 file and read only the AOI's 9km cell (no full downloads; each file is ~140MB)
#results are appended to a cache CSV after every batch, so an interrupted run resumes where it stopped
def extract_smap_point(cfg: dict, granules: list, root: str | Path = ".", batch_size: int = 50) -> pd.DataFrame:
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
            rows.append(row)
        pd.DataFrame(rows).to_csv(cache, mode="a", header=not cache.exists(), index=False)
        print(f"  extracted {min(start + batch_size, len(todo))}/{len(todo)}")

    df = pd.read_csv(cache, parse_dates=["time"])
    df[list(smap_vars)] = df[list(smap_vars)].where(df[list(smap_vars)] != smap_fill)
    return df.sort_values("time").reset_index(drop=True)



