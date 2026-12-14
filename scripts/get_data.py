# get all data for one site from its config file:
#  1. PhenoCam 1-day GCC summary (one CSV download)
#  2. HLS GCC over the AOI (streamed; only the AOI window is read from each file)
#  3. SMAP L4 soil moisture for the AOI's 9 km cell (streamed; failed files retried in later passes)
# results are cached in data/<site>/ and outputs/<site>/; a record of the run is written to outputs/<site>/data_log.txt

# TO USE: pixi run get-data --config config/site_config.yaml [--skip-hls] [--skip-smap]

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from utils import *  # noqa: E402,F403


def main():
    parser = argparse.ArgumentParser(description="Get PhenoCam, HLS, and SMAP data for one site.")
    parser.add_argument("--config", default="config/site_config.yaml", help="path to the site config file")
    parser.add_argument("--skip-hls", action="store_true", help="skip HLS streaming")
    parser.add_argument("--skip-smap", action="store_true", help="skip SMAP streaming")
    args = parser.parse_args()

    cfg = load_config(root / args.config)
    paths = get_paths(cfg, root)
    log = [
        f"Data log for site {cfg['site']['name']}",
        f"run: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"config: {args.config}",
        f"years: {cfg['period']['start_year']}-{cfg['period']['end_year']}",
    ]

    #1. PhenoCam
    pc = load_phenocam_gcc(cfg, root)
    log.append(f"PhenoCam {cfg['site']['phenocam_site']} ROI {cfg['site']['phenocam_roi']}: {pc['gcc_90'].notna().sum()} days with gcc_90")

    #2. HLS (skipped if the streamed CSV already exists; delete it to stream again)
    if not args.skip_hls:
        out = paths["output"] / f"hls_gcc_aoi{cfg['hls']['aoi_size_pixels']}.csv"
        if out.exists():
            log.append(f"HLS v{cfg['hls']['version']}: using existing {out.name} (delete it to stream again)")
        else:
            granules = search_hls(cfg)
            raw = hls_gcc_timeseries_stream(cfg, granules, root)
            log.append(f"HLS v{cfg['hls']['version']}: {len(granules)} granules found, {len(raw)} read, saved {out.name}")

    #3. SMAP (only files not already cached are streamed; repeated passes retry failures)
    if not args.skip_smap:
        granules = subset_smap_granules(search_smap(cfg), cfg)
        names = {g["umm"]["GranuleUR"] for g in granules}
        max_passes = cfg.get("streaming", {}).get("max_passes", 3)
        wait = cfg.get("streaming", {}).get("wait_minutes", 10)
        for n in range(1, max_passes + 1):
            df = extract_smap_point(cfg, granules, root, batch_size=10)
            missing = len(names - set(df["granule"]))
            print(f"SMAP pass {n}: {missing} files still missing")
            if missing == 0 or n == max_passes:
                break
            print(f"waiting {wait} minutes before retrying...")
            time.sleep(wait * 60)
        log.append(
            f"SMAP {cfg['smap']['short_name']} v{cfg['smap']['version']} (months {cfg['smap']['months']}, "
            f"snapshot {cfg['smap']['snapshot']}): {len(names) - missing} of {len(names)} files read, {missing} missing after {n} pass(es)"
        )

    (paths["output"] / "data_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()