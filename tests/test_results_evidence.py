"""
Every number the README states about the benchmark must be reproducible from the committed
results files. These tests recompute them from results/per_image.csv.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from significance import analyse, scene_of  # noqa: E402

PER = pd.read_csv(ROOT / "results" / "per_image.csv")
METRICS = json.loads((ROOT / "results" / "metrics.json").read_text())
README = (ROOT / "README.md").read_text(encoding="utf-8")
SIG = analyse(PER)


def test_600_tiles_per_method():
    assert PER.groupby("method").size().eq(600).all()
    assert METRICS["n_test_tiles"] == 600


def test_per_image_means_match_metrics_summary():
    means = PER.groupby("method")[["psnr", "ssim", "sam", "gmsd"]].mean()
    for method, row in METRICS["summary"].items():
        for k in ("psnr", "ssim", "sam", "gmsd"):
            assert row[k] == pytest.approx(means.loc[method, k], rel=1e-6), (method, k)


def test_headline_psnr_and_pix2pix_gain():
    main = PER[PER.method == METRICS["main"]].psnr.mean()
    assert round(main, 2) == 14.33
    assert round(SIG["comparisons"]["pix2pix"]["mean_diff_db"], 2) == 1.75


def test_readme_p_013_is_the_unet_comparison_not_pix2pix():
    c = SIG["comparisons"]
    assert round(c["unet_l1"]["tile_level_wilcoxon_p"], 3) == 0.013
    assert c["pix2pix"]["tile_level_wilcoxon_p"] < 1e-10      # p = 0.013 does NOT describe Pix2Pix


def test_scene_level_caveat_is_documented_and_true():
    # The U-Net gain is not significant when scenes (not tiles) are the unit of analysis.
    assert SIG["comparisons"]["unet_l1"]["scene_level_ci_excludes_zero"] is False
    assert "scene level" in README.lower() or "scene-level" in README.lower()
    assert "results/significance.json" in README


def test_pix2pix_gain_survives_scene_level_analysis():
    c = SIG["comparisons"]["pix2pix"]
    assert c["scene_level_ci_excludes_zero"] and c["scenes_where_main_wins"] == SIG["n_scenes"]


def test_scene_parser():
    assert scene_of("ROIs1970_fall_s1_113_p196.png") == "ROIs1970_fall_113"
    with pytest.raises(ValueError):
        scene_of("garbage.png")


def test_committed_significance_file_is_current():
    committed = json.loads((ROOT / "results" / "significance.json").read_text())
    assert committed["comparisons"]["unet_l1"]["tile_level_wilcoxon_p"] == pytest.approx(
        SIG["comparisons"]["unet_l1"]["tile_level_wilcoxon_p"])
