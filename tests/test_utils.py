import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from utils import (
    agreement_stats,
    compare_phenology,
    compute_gcc,
    double_logistic,
    drop_excluded_scenes,
    extract_phenology_dates,
    fmask_bad,
    hls_daily,
    load_config,
    load_hls_cache,
    phenology_table,
    smap_slots,
    smap_solar_noon_slot,
    subset_smap_granules,
)


@pytest.fixture
def barr_config():
    return load_config(ROOT / "config" / "BARR.yaml")


def test_compute_gcc():
    red = np.array([1, 2, 0, 1, 1, -9999, 1, 1])
    green = np.array([2, 3, 1, -1, 1, 1, -9999, 1])
    blue = np.array([1, 5, 1, 1, 0, 1, 1, -9999])
    np.testing.assert_allclose(
        compute_gcc(red, green, blue),
        [0.5, 0.3, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
        equal_nan=True,
    )


def test_fmask_bad_selected_bits_and_fill():
    mask = np.array([0, 2, 32, 64, 66, 255], dtype=np.uint8)
    np.testing.assert_array_equal(
        fmask_bad(mask, ["cloud", "water"]),
        [False, True, True, False, True, True],
    )
    np.testing.assert_array_equal(fmask_bad(mask, []), mask == 255)


@pytest.mark.parametrize("lon", [-180, -156.62, -45, 0, 90, 180])
def test_smap_solar_noon_slot(lon):
    assert smap_solar_noon_slot(lon) in smap_slots
    if lon == -156.62:
        assert smap_solar_noon_slot(lon) == "223000"


def test_subset_smap_granules():
    def granule(timestamp):
        return {"umm": {"GranuleUR": f"SMAP_L4_SM_gph_{timestamp}_Vv8012_001.h5"}}

    granules = [
        granule("20220601T223000"),
        granule("20220715T223000"),
        granule("20220601T193000"),
        granule("20220531T223000"),
        granule("20220801T223000"),
    ]
    cfg = {"site": {"lon": -156.62}, "smap": {"months": [6, 7], "snapshot": "solar_noon"}}
    assert subset_smap_granules(granules, cfg) == granules[:2]


@pytest.mark.parametrize("cfg", [{"qc": {"exclude_hls_scenes": []}}, {"qc": {}}, {}])
def test_drop_excluded_scenes_empty_or_missing(cfg):
    scenes = pd.DataFrame({"date": pd.to_datetime(["2022-07-02"]), "sensor": ["L30"]})
    pd.testing.assert_frame_equal(drop_excluded_scenes(scenes, cfg), scenes)


def test_drop_excluded_scenes_only_matching_sensor_and_date():
    scenes = pd.DataFrame({
        "date": pd.to_datetime(["2022-07-02", "2022-07-02", "2022-07-03", "2022-07-04"]),
        "sensor": ["L30", "S30", "L30", "L30"],
    })
    cfg = {"qc": {"exclude_hls_scenes": ["L30 2022-07-02", "L30 2022-07-03"]}}
    pd.testing.assert_frame_equal(
        drop_excluded_scenes(scenes, cfg), scenes.iloc[[1, 3]].reset_index(drop=True)
    )


def test_hls_daily_filters_and_weights_scenes():
    scenes = pd.DataFrame({
        "date": pd.to_datetime(["2022-07-02", "2022-07-02", "2022-07-02", "2022-07-03"]),
        "sensor": ["L30", "S30", "L30", "S30"],
        "gcc_mean": [0.2, 0.6, 0.9, 0.8],
        "n_valid": [3, 6, 1, 1],
        "valid_fraction": [0.5, 1.0, 0.49, 0.1],
    })
    daily = hls_daily(scenes, min_valid_fraction=0.5)
    assert len(daily) == 1
    row = daily.iloc[0]
    assert row["date"] == pd.Timestamp("2022-07-02")
    assert row["gcc"] == pytest.approx((0.2 * 3 + 0.6 * 6) / 9)
    assert row["n_valid"] == 9
    assert row["n_obs"] == 2
    assert row["sensors"] == "L30+S30"


@pytest.fixture
def seasonal_curve():
    doy = np.arange(90, 301)
    values = double_logistic(doy, 0.2, 0.6, 0.15, 140, 0.15, 240)
    return doy, values


def test_phenology_crossings_with_noise(seasonal_curve):
    doy, values = seasonal_curve
    noise = np.random.default_rng(42).normal(0, 0.0002, size=len(doy))
    dates = extract_phenology_dates(doy, values + noise, threshold=0.5)
    assert dates["sos"] == pytest.approx(140, abs=2)
    assert dates["eos"] == pytest.approx(240, abs=2)


def test_phenology_no_eos_before_decline(seasonal_curve):
    doy, values = seasonal_curve
    before_decline = doy <= 165
    dates = extract_phenology_dates(doy[before_decline], values[before_decline])
    assert np.isnan(dates["eos"])


def test_phenology_no_pos_for_last_day_peak():
    doy = np.arange(100, 121)
    dates = extract_phenology_dates(doy, np.linspace(0.2, 0.6, len(doy)))
    assert np.isnan(dates["pos"])


def test_phenology_fewer_than_min_obs(seasonal_curve):
    doy, values = seasonal_curve
    dates = extract_phenology_dates(doy[:4], values[:4], min_obs=5)
    assert all(np.isnan(dates[metric]) for metric in ("sos", "pos", "eos"))


def test_agreement_stats():
    comparison = pd.DataFrame({
        "diff_sos": [-2.0, 1.0, 4.0, np.nan],
        "diff_pos": [3.0, np.nan, -1.0, np.nan],
        "diff_eos": [np.nan, np.nan, np.nan, np.nan],
    })
    stats = agreement_stats(comparison).set_index("metric")
    assert stats.loc["SOS", "n_years"] == 3
    assert stats.loc["SOS", "bias"] == pytest.approx(1.0)
    assert stats.loc["SOS", "mae"] == pytest.approx(7 / 3)
    assert stats.loc["SOS", "rmse"] == pytest.approx(np.sqrt(7))
    assert stats.loc["POS", "n_years"] == 2
    assert stats.loc["POS", "bias"] == pytest.approx(1.0)
    assert stats.loc["POS", "mae"] == pytest.approx(2.0)
    assert stats.loc["POS", "rmse"] == pytest.approx(np.sqrt(5))
    assert stats.loc["EOS", "n_years"] == 0
    assert stats.loc["EOS", ["bias", "mae", "rmse"]].isna().all()


def test_load_config_rejects_missing_key(tmp_path, barr_config):
    del barr_config["site"]["lat"]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(barr_config))
    with pytest.raises(KeyError, match=r"site\.lat"):
        load_config(path)


def test_load_config_rejects_even_aoi_size(tmp_path, barr_config):
    barr_config["hls"]["aoi_size_pixels"] = 4
    path = tmp_path / "even.yaml"
    path.write_text(yaml.safe_dump(barr_config))
    with pytest.raises(ValueError, match="aoi_size_pixels"):
        load_config(path)


@pytest.mark.parametrize(
    "path",
    sorted([*(ROOT / "config").glob("*.yaml"), *(ROOT / "config").glob("*.yml")]),
    ids=lambda p: p.name,
)
def test_all_configs_load(path):
    assert load_config(path)


def test_barr_qc_is_top_level(barr_config):
    assert {"L30 2022-07-02", "L30 2022-07-03"} <= set(
        barr_config["qc"]["exclude_hls_scenes"]
    )


@pytest.fixture
def barr_hls_daily(barr_config):
    size = barr_config["hls"]["aoi_size_pixels"]
    cache = ROOT / barr_config["paths"]["output_dir"] / barr_config["site"]["name"] / f"hls_gcc_aoi{size}.csv"
    if not cache.is_file():
        pytest.skip(f"HLS cache missing: {cache}")
    raw = load_hls_cache(barr_config, root=ROOT)
    return hls_daily(drop_excluded_scenes(raw, barr_config), barr_config["hls"]["min_valid_fraction"])


def test_barr_hls_clear_days(barr_hls_daily):
    assert barr_hls_daily.groupby("year").size().to_dict() == {
        2021: 13, 2022: 15, 2023: 18, 2024: 8, 2025: 21,
    }


def test_barr_cached_phenology_agreement(barr_config, barr_hls_daily):
    site = barr_config["site"]
    cache = (
        ROOT / barr_config["paths"]["data_dir"] / site["name"] / "phenocam"
        / f"{site['phenocam_site']}_{site['phenocam_roi']}_1day.csv"
    )
    if not cache.is_file():
        pytest.skip(f"PhenoCam cache missing: {cache}")
    pc = pd.read_csv(cache, comment="#", parse_dates=["date"])
    period = barr_config["period"]
    month_day = pc["date"].dt.strftime("%m-%d")
    pc = pc[
        pc["year"].between(period["start_year"], period["end_year"])
        & month_day.between(period["season_start"], period["season_end"])
    ]
    hls_pheno = phenology_table(barr_hls_daily, "gcc", barr_config, "HLS")
    pc_pheno = phenology_table(pc, "gcc_90", barr_config, "PhenoCam")
    stats = agreement_stats(compare_phenology(hls_pheno, pc_pheno)).set_index("metric")
    expected = {
        "SOS": (5, -2.2, 3.5, 4.1),
        "POS": (4, 4.5, 4.5, 6.7),
        "EOS": (3, 9.7, 9.7, 10.3),
    }
    for metric, (n_years, bias, mae, rmse) in expected.items():
        assert stats.loc[metric, "n_years"] == n_years
        assert stats.loc[metric, "bias"] == pytest.approx(bias, abs=0.1)
        assert stats.loc[metric, "mae"] == pytest.approx(mae, abs=0.1)
        assert stats.loc[metric, "rmse"] == pytest.approx(rmse, abs=0.1)
