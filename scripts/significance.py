"""
Paired significance of the final model vs each baseline, at TWO levels.

  tile level  : paired Wilcoxon over the 600 test tiles (what the paper/README report).
  scene level : tiles from one scene are spatially correlated, so the independent unit is the
                scene (8 test scenes). We average the per-tile paired difference within each
                scene, then report a scene-clustered bootstrap CI and a sign count.

The tile-level p-value treats 600 correlated tiles as independent (pseudo-replication) and is
therefore optimistic. Reading both levels together is the honest summary.

Usage:  python scripts/significance.py            -> results/significance.json
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
MAIN = "ours_r18_cond_noadv"          # the validation-selected final model (results/metrics.json["main"])
BASELINES = ["pix2pix", "lee_pix2pix", "unet_l1", "mean_color", "ours_noadv"]
_SCENE = re.compile(r"^(ROIs\d+_[a-z]+)_s1_(\d+)_p\d+\.png$")


def scene_of(filename: str) -> str:
    m = _SCENE.match(filename)
    if not m:
        raise ValueError(f"cannot parse scene from {filename!r}")
    return f"{m.group(1)}_{m.group(2)}"


def analyse(per_image: pd.DataFrame, main: str = MAIN, baselines=BASELINES, seed: int = 0, n_boot: int = 10000):
    wide = per_image.pivot(index="file", columns="method", values="psnr")
    scenes = pd.Series({f: scene_of(f) for f in wide.index})
    rng = np.random.default_rng(seed)
    out = {"metric": "psnr_db", "main": main, "n_tiles": int(len(wide)),
           "n_scenes": int(scenes.nunique()), "seed": seed, "comparisons": {}}
    for b in baselines:
        diff = wide[main] - wide[b]
        by_scene = diff.groupby(scenes).mean()
        boot = np.array([rng.choice(by_scene.values, len(by_scene)).mean() for _ in range(n_boot)])
        ci = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
        out["comparisons"][b] = {
            "mean_diff_db": float(diff.mean()),
            "tile_level_wilcoxon_p": float(wilcoxon(wide[main], wide[b]).pvalue),
            "scene_level_mean_diff_db": float(by_scene.mean()),
            "scene_level_bootstrap_ci95": ci,
            "scenes_where_main_wins": int((by_scene > 0).sum()),
            "scene_diffs_db": {k: float(v) for k, v in by_scene.items()},
            "scene_level_ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
        }
    return out


def _round(obj, sig=6):
    """Round to significant figures (decimals would zero tiny p-values) for cross-platform-stable JSON."""
    if isinstance(obj, float):
        return float(f"{obj:.{sig}g}")
    if isinstance(obj, dict):
        return {k: _round(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, sig) for v in obj]
    return obj


def main() -> int:
    df = pd.read_csv(ROOT / "results" / "per_image.csv")
    res = analyse(df)
    (ROOT / "results" / "significance.json").write_text(json.dumps(_round(res), indent=2) + "\n")
    for b, r in res["comparisons"].items():
        flag = "significant" if r["scene_level_ci_excludes_zero"] else "NOT significant"
        print(f"{b:12s} d={r['mean_diff_db']:+.2f} dB | tile p={r['tile_level_wilcoxon_p']:.3g} | "
              f"scene CI=({r['scene_level_bootstrap_ci95'][0]:+.2f},{r['scene_level_bootstrap_ci95'][1]:+.2f}) "
              f"wins {r['scenes_where_main_wins']}/{res['n_scenes']} -> {flag} at scene level")
    return 0


if __name__ == "__main__":
    sys.exit(main())
