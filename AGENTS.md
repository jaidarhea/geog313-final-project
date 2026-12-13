# Project Summary
The goal of this project is to create a reproducible workflow that compares satellite-derived vegetation phenology with near-surface PhenoCam observations at the NEON Utqiaġvik (BARR) site in Alaska for the years 2021-2025. Harmonized Landsat Sentinel-2 (HLS) green chromatic coordinate (GCC) is extracted over an area of interest (AOI) inside the PhenoCam field of view, start of season (SOS), peak of season (POS), and end of season (EOS) are extracted from both sources using the same threshold method, and SMAP L4 soil moisture is related to the timing and length of growing season.

# Questions
1. How closely do HLS-derived SOS, POS, and EOS match PhenoCam-derived dates at Utqiaġvik, Alaska across the timeframe of 2021-2025?
2. Does SMAP-derived soil moisture relate to the timing and length of the growing season?
3. Can the workflow be rerun at another PhenoCam site by changing only a config file?

# Repository Layout
- config/BARR.yaml: all site settings, inclduing location, years, thresholds, and paths
- src/utils.py: all data access and processing functions
- notebooks/: analysis and visualization only
- data/: raw downloads
- outputs/BARR/: processed tables and figures
- pixi.toml and pixi.lock: environment, run everything with pixi run

# Data Sources
1. HLS v2.0 (HLSL30 + HLSS30), 30m
Used for GCC time series over the AOI; Fmask for clouds, shadow, snow/ice, and water. Access through search_hls, download_hls (earthaccess)
2. PhenoCAM NEON.D18.BARR.DP1.00033, ROI TN_1000
Used for daily gcc_90, the validation reference. Access through load_phenocam_gcc
3. SMAP L4 (SPL4SMGP), 9km, 3-hourly
Used for surface and root-zone soil moisture, snow mass. Access through search_smap, extract_smap_point (earthaccess)

# Functions To Use
Always import from src/utils.py:
        import sys; sys.path.insert(0, "../src")
        from utils import *
        cfg = load_config("../config/BARR.yaml")

- PhenoCam: load_phenocam_gcc(cfg)
- HLS: load_hls_cache(cfg, root="..") -> drop_excluded_scenes(raw, cfg) -> hls_daily(..., cfg["hls"]["min_valid_fraction"])
- Phenology: phenology_table(df, value_col, cfg, source) and smoothed_curves(df, value_col, cfg, source)
    - PhenoCam column: gcc_90; HLS column: gcc
- Validation: compare_phenology(hls_pheno, pc_pheno) -> agreement_stats(comparison)
- SMAP: load_smap_cache(cfg, root="..") -> smap_daily(...) -> ...

# Rules
1. Use functions from src/utils.py.
2. If a new function is needed, add it to src/utils.py with a comment explaining what it does, and tell the user what was added.
3. Read every setting from the config file. Never hard-code lat/lon, years, thresholds, or site names.
4. Do not change the phenology method, threshold, smoothing settings, or Fmask bits without asking.
5. Do not download data or run SMAP extraction sin the notebook, load cached files from data/.
6. Do not add dependencies to pixi.toml without asking.
7. Add a short markdown cell before each figure explaining what it shows.
8. With n = 5 years, describe correlations as exploratory and do not report p-values as findings.
9. The notebook is in notebooks/, so always pass root=".." to functions that take a root argument.