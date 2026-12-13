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

