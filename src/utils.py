from __future__ import annotations
import re
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

pheno_metrics = ("sos", "pos", "eos")

#configuration and paths
required_config = {
    "site": ["name", "phenocam_site", "phenocam_roi", "lat", "lon"],
    "period": ["start_year", "end_year", "season_start", "season_end"],
    "hls": ["version", "aoi_size_pixels", "fmask_bits", "min_valid_fraction"],
    "smap": ["short_name", "version", "snow_mass_threshold", "early_window", "summer_window"],
    "phenology": ["threshold"],
    "paths": ["data_dir", "output_dir"],
}