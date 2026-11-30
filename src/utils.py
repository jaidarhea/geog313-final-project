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

