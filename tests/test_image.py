import numpy as np
import pandas as pd
import pytest
from pyem.star import Relion
from restore import image
from restore.preprocess import preprocess, postprocess

ROW = pd.Series({Relion.DEFOCUSU: 15000., Relion.DEFOCUSV: 14000., Relion.DEFOCUSANGLE: 30.,
                 Relion.VOLTAGE: 300., Relion.AC: 0.07, Relion.CS: 2.7})


def bandlimited(shape, frac, rng):
    """Random image with no power above `frac` of Nyquist."""
    ft = image.rfft2(rng.standard_normal(shape))
    s, _ = image.freq_grid(shape, 1.)
    return image.irfft2(ft * (s < 0.5 * frac), shape)


@pytest.mark.parametrize("shape", [(64, 64), (96, 64), (65, 64), (64, 67)])
def test_crop_pad_roundtrip(shape):
    rng = np.random.default_rng(0)
    img = bandlimited(shape, 0.4, rng)
    small = tuple(2 * (n // 4) for n in shape)
    ft = image.fourier_crop(image.rfft2(img), shape, small)
    binned = image.irfft2(ft, small)
    assert np.isclose(binned.std(), img.std(), rtol=1e-6)  # Intensity scale kept.
    back = image.irfft2(image.fourier_pad(image.rfft2(binned), small, shape), shape)
    assert np.allclose(back, img, atol=1e-10)


def test_crop_same_shape_is_identity():
    ft = image.rfft2(np.random.default_rng(0).standard_normal((33, 47)))
    assert image.fourier_crop(ft, (33, 47), (33, 47)) is ft


def test_binned_shape():
    assert image.binned_shape((4096, 4096), 1.0, 4.0) == (2048, 2048)
    assert image.binned_shape((4092, 5760), 0.83, 4.5) == (1510, 2126)
    assert image.binned_shape((100, 101), 3.0, 4.5) == (100, 101)  # Never upsample.
    my, mx = image.binned_shape((4092, 5760), 0.83, 4.5)
    assert 0.83 * 4092 / my <= 2.25 and 0.83 * 5760 / mx <= 2.25


def test_bandpass():
    s = np.array([0., 1 / 2000, 1 / 50, 1 / 10, 1 / 2.])
    f = image.bandpass(s, 1 / 200, 1 / 4.5)
    assert f[0] == 0 and f[1] < 1e-6
    assert np.allclose(f[2:4], 1, atol=1e-3)
    assert f[4] < 1e-3


def test_phaseflip_is_involution():
    sign = image.ctf_sign((64, 80), 1.2, ROW)
    assert sign.shape == (64, 41)
    assert set(np.unique(sign)) == {-1., 1.}
    assert np.all(sign * sign == 1)


def test_phase_shift_is_used():
    shifted = ROW.copy()
    shifted[Relion.PHASESHIFT] = 90.
    assert np.any(image.ctf_sign((64, 64), 1.2, ROW) != image.ctf_sign((64, 64), 1.2, shifted))


def test_freq_grid_not_modified_by_ctf():
    s0 = image.freq_grid((64, 64), 1.2)[0].copy()
    image.ctf_sign((64, 64), 1.2, ROW)
    assert np.array_equal(s0, image.freq_grid((64, 64), 1.2)[0])


def test_normalize_batch():
    x = np.random.default_rng(0).standard_normal((3, 16, 16)) * [[[1.]], [[5.]], [[0.]]] + 7
    y, sigma = image.normalize(x)
    assert np.allclose(y[:2].std(axis=(1, 2)), 1) and np.allclose(y.mean(axis=(1, 2)), 0)
    assert np.all(y[2] == 0) and sigma.shape == (3, 1, 1)


@pytest.mark.parametrize("n,tile,overlap", [(100, 32, 8), (64, 32, 0), (33, 32, 8), (20, 32, 8), (512, 128, 64)])
def test_tiles_cover(n, tile, overlap):
    starts = image.tile_starts(n, tile, overlap)
    w = image.tile_weights(n, tile, overlap)
    t = w.shape[1]
    cover = np.zeros(n)
    for s, row in zip(starts, w):
        cover[s:s + t] += row
    assert starts[0] == 0 and starts[-1] + t == n
    assert np.all(cover > 0.4)
    assert np.all(np.diff(starts) <= tile - overlap)


def test_patches_keep_edges():
    img = np.arange(50 * 70).reshape(50, 70)
    p = image.patches(img, 32)
    assert p.shape == (6, 32, 32)
    assert p[-1][-1, -1] == img[-1, -1]


def test_preprocess_postprocess_roundtrip():
    """With an identity 'network', the output is the band-passed input."""
    rng = np.random.default_rng(1)
    img = rng.standard_normal((2, 96, 128))
    apix, res = 1.0, 4.0
    sign = np.array([image.ctf_sign((96, 128), apix, ROW)] * 2)
    x, sigma, ft = preprocess(img, apix, res, sign=sign)
    assert x.shape == (2, 48, 64) and x.dtype == np.float32
    assert np.allclose(x.std(axis=(1, 2)), 1, atol=1e-5)
    out = postprocess(x, sigma, (96, 128), apix, res, sign=sign)
    s, _ = image.freq_grid((96, 128), apix)
    inband = (s > 1 / 50) & (s < 1 / 10)  # Flat part of both filters.
    assert np.allclose(image.rfft2(out)[:, inband], image.rfft2(img)[:, inband], rtol=1e-3, atol=1e-2)
    assert np.allclose(image.rfft2(out)[:, s > 1 / 4.], 0, atol=1e-3)


def test_merge_keeps_high_frequencies():
    rng = np.random.default_rng(2)
    img = rng.standard_normal((96, 96))
    x, sigma, ft = preprocess(img, 1.0, 4.0)
    out = postprocess(x, sigma, (96, 96), 1.0, 4.0, merge_ft=ft)
    s, _ = image.freq_grid((96, 96), 1.0)
    hi = s > 1 / 3.5
    ratio = image.rfft2(out)[hi] / image.rfft2(img)[hi]
    assert np.allclose(ratio.imag, 0, atol=1e-5)  # Phases of the noisy image kept.
    assert np.allclose(ratio.real, ratio.real[0], rtol=1e-4) and ratio.real[0] > 0
