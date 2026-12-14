# A Reproducible Workflow for Linking Satellite-derived Vegetation Phenology and Soil Moisture with PhenoCam Validation

Final Project for GEOG313: Advanced Python for Geospatial Analytics at Clark University

Author: Jaida Rhea

## Project Summary
This project builds satellite vegetation phenology time series from Harmonized Landsat and Sentinel-2 (HLS) imagery for an area of interest within a PhenoCam field of view, calculates start of season (SOS), peak of season (POS), and end of season (EOS) using the same threshold method and compares the two. It also relates NASA SMAP soil moisture to the timing and length of the green season. The analysis is run for the NEON site in Utqiaġvik, Alaska (BARR) for the years 2021-2025, but every site-specific setting is located in one config file so the workflow can be rerun for any PhenoCam site.

## Data
Data is downloaded using the code provided, not stored in this repository.

1. HLS L30 + S30 v2.0 (red, green, blue, NIR, Fmask); NASA LP DAAC, satellite-derived vegetation greenness (NDVI, GCC)
2. SMAP L4 SPL4SMGP v008 (surface and root-zone soil moisture); NASA NSIDC DAAC, soil moisture
3. PhenoCam 1-day summaries (gcc_90); PhenoCam Network, validation

## Requirements
- pixi: installs the exact environment from 'pixi.lock'
- A free NASA Earthdata account: (https://urs.earthdata.nasa.gov) for HLS and SMAP downloads

## Steps for Reproducibility
Setup (bash):
    
    git clone git@github.com:jaidarhea/geog313-final-project.git
    cd geog313-final-project
    pixi install

The first download will ask for your Earthdata username and password and saves them to '~/.netrc' (outside this repository)

Running the workflow (bash)
    
    pixi run jupyter lab

Outputs are written to 'data/' and 'output/'

Running for a different site:
1. Copy 'config/BARR.yaml' to 'config/<SITE>.yaml'
2. Edit site name, PhenoCam ROI, coordinates, area of interest, timeframe (years), and HLS tile
3. Set config file at top of each notebook and rerun

Running tests (bash)

    pixi run test

## Repository Structure
    config/     site settings
    src/        reusable functions
    notebooks/  workflow notebooks for analysis and visualization
    data/       downloaded data
    output/     results and figures
    pixi.toml/  environment definition
    pixi.lock/  exact package versions

## Important Notes / Disclaimers
- Clear HLS views are limited in August in Utqiaġvik because of clouds so EOS dates from HLS are less certain than SOS dates.
- One SMAP grid cell is approximately 9km wide and in Utqiaġvik includes ocean and lakes. Check what the SMAP cell covers at other sites.
- SMAP standard products from 14 May to 28 July 2026 had a geolocation issue and are being reprocessed; use the corrected files if looking at 2026.
- Viewing geometry differs between PhenoCam and HLS which was not accounted for; see reflection.md for more details.
- Parts of the code in this project were created using agentic AI (GitHub CoPilot) based on a human-written AGENTS.md file following assignment / course instructions.

## License
MIT License; see 'LICENSE'

## Acknowledgements 
HLS and SMAP data courtesy of NASA. PhenoCam data from the PhenoCam Network. The PhenoCam at Utqiaġvik is located at a National Ecological Observatory Network (NEON) site, sponsored by the U.S. National Science Foundation and operated by Battelle.