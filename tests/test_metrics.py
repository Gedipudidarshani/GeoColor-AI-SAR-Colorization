"""Metrics against hand-computed values."""
import math

import numpy as np

from metrics import calculate_psnr, calculate_sam, calculate_ssim


def test_psnr_hand_computed():
    gt = np.zeros((8, 8, 3), np.float32)
    pred = np.full_like(gt, 0.1)             # MSE = 0.01 -> PSNR = 10*log10(1/0.01) = 20 dB
    assert math.isclose(calculate_psnr(gt, pred), 20.0, abs_tol=1e-4)


def test_psnr_is_symmetric_and_monotone():
    gt = np.random.default_rng(0).random((16, 16, 3)).astype(np.float32)
    near, far = np.clip(gt + 0.01, 0, 1), np.clip(gt + 0.2, 0, 1)
    assert calculate_psnr(gt, near) > calculate_psnr(gt, far)
    assert math.isclose(calculate_psnr(gt, near), calculate_psnr(near, gt), rel_tol=1e-6)


def test_ssim_identity_is_one():
    img = np.random.default_rng(1).random((32, 32, 3)).astype(np.float32)
    assert math.isclose(calculate_ssim(img, img), 1.0, abs_tol=1e-6)


def test_sam_orthogonal_vectors_are_90_degrees():
    a = np.zeros((1, 1, 3), np.float32)
    a[..., 0] = 1
    b = np.zeros((1, 1, 3), np.float32)
    b[..., 1] = 1
    assert math.isclose(calculate_sam(a, b), 90.0, abs_tol=1e-4)


def test_sam_is_scale_invariant_and_zero_for_parallel():
    a = np.array([[[0.2, 0.4, 0.6]]], np.float32)
    assert math.isclose(calculate_sam(a, 3 * a), 0.0, abs_tol=1e-3)


def test_sam_all_zero_input_is_explicitly_undefined_without_warning():
    import warnings
    z = np.zeros((2, 2, 3), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")           # numpy "mean of empty slice" must not leak out
        assert math.isnan(calculate_sam(z, z))


def test_sam_skips_zero_pixels_but_scores_the_rest():
    a = np.zeros((1, 2, 3), np.float32)
    a[0, 1] = [1, 0, 0]
    b = np.zeros((1, 2, 3), np.float32)
    b[0, 1] = [0, 1, 0]
    assert math.isclose(calculate_sam(a, b), 90.0, abs_tol=1e-4)
