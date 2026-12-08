"""Leakage checks on the committed scene-level split (the 'strict scene-level split' claim)."""
import json
from pathlib import Path

import pytest

SPLITS = json.loads((Path(__file__).resolve().parents[1] / "splits.json").read_text())


def rois(name):
    return {t["roi"] for t in SPLITS[name]}


@pytest.mark.parametrize("a,b", [("train", "val"), ("train", "test"), ("val", "test")])
def test_no_scene_appears_in_two_splits(a, b):
    assert rois(a).isdisjoint(rois(b)), f"scenes shared between {a} and {b}: {rois(a) & rois(b)}"


def test_no_tile_appears_in_two_splits():
    def key(name):
        return {t["sar"] for t in SPLITS[name]}

    assert key("train").isdisjoint(key("test"))
    assert key("train").isdisjoint(key("val"))
    assert key("val").isdisjoint(key("test"))


def test_roi_assignment_matches_tiles():
    for split in ("train", "val", "test"):
        for t in SPLITS[split]:
            assert SPLITS["roi_assignment"][t["roi"]] == split


def test_split_sizes_match_readme():
    assert len(SPLITS["test"]) == 3847
    assert len(rois("test")) >= 8


def test_every_test_tile_has_paired_optical_target():
    assert all(t["sar"] and t["opt"] and t["cls"] for t in SPLITS["test"])
