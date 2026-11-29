import numpy as np
import pandas as pd
import pytest
import torch
from pyem import ctf as pyem_ctf
from pyem.star import Relion
from restore import image
from restore.preprocess import preprocess, postprocess

ROW = pd.Series({Relion.DEFOCUSU: 15000., Relion.DEFOCUSV: 14000., Relion.DEFOCUSANGLE: 30.,
                 Relion.VOLTAGE: 300., Relion.AC: 0.07, Relion.CS: 2.7})
P = image.ctf_params(ROW)


def randn(*shape, seed=0, dtype=torch.float64):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal(shape)).to(dtype)


def bandlimited(shape, frac):
    """Random image with no power above `frac` of Nyquist."""
    s, _ = image.freq_grid(shape, 1.)
    return image.irfft2(image.rfft2(randn(*shape)) * (s < 0.5 * frac), shape)


@pytest.mark.parametrize("shape", [(64, 64), (96, 64), (65, 64), (64, 67)])
def test_crop_pad_roundtrip(shape):
    img = bandlimited(shape, 0.4)
    small = tuple(2 * (n // 4) for n in shape)
    ft = image.fourier_crop(image.rfft2(img), shape, small)
    binned = image.irfft2(ft, small)
    assert torch.isclose(binned.std(correction=0), img.std(correction=0), rtol=1e-6)  # Intensity scale kept.
    back = image.irfft2(image.fourier_pad(image.rfft2(binned), small, shape), shape)
    assert torch.allclose(back, img, atol=1e-10)


def test_crop_same_shape_is_identity():
    ft = image.rfft2(randn(33, 47))
    assert image.fourier_crop(ft, (33, 47), (33, 47)) is ft


def test_binned_shape():
    assert image.binned_shape((4096, 4096), 1.0, 4.0) == (2048, 2048)
    assert image.binned_shape((4092, 5760), 0.83, 4.5) == (1510, 2126)
    assert image.binned_shape((100, 101), 3.0, 4.5) == (100, 101)  # Never upsample.
    my, mx = image.binned_shape((4092, 5760), 0.83, 4.5)
    assert 0.83 * 4092 / my <= 2.25 and 0.83 * 5760 / mx <= 2.25


def test_bandpass():
    s = torch.tensor([0., 1 / 2000, 1 / 50, 1 / 10, 1 / 2.])
    f = image.bandpass(s, 1 / 200, 1 / 4.5)
    assert f[0] == 0 and f[1] < 1e-6
    assert torch.allclose(f[2:4], torch.ones(2), atol=1e-3)
    assert f[4] < 1e-3


def test_ctf_matches_pyem():
    """The torch CTF follows pyem's convention, with astigmatism and phase shift."""
    row = ROW.copy()
    row[Relion.PHASESHIFT] = 40.
    s, a = image.freq_grid((64, 80), 1.2)
    ref = pyem_ctf.eval_ctf(s.numpy().astype(float), a.numpy().astype(float), 15000., 14000., 30., 40.,
                            300., 0.07, 2.7, bf=0, lp=0)
    assert np.allclose(image.ctf(s, a, image.ctf_params(row)).numpy(), ref, atol=2e-3)
    batch = image.ctf(s, a, np.stack([P, image.ctf_params(row)]))
    assert batch.shape == (2, 64, 41) and not torch.allclose(batch[0], batch[1])


def test_ctf_params_defaults():
    table = pd.DataFrame([ROW.drop(Relion.DEFOCUSANGLE)] * 3)
    p = image.ctf_params(table)
    assert p.shape == (3, 7) and p.dtype == np.float32
    assert np.all(p[:, 2] == 0) and np.all(p[:, 3] == 0) and np.all(p[:, 4] == 300)


def test_phaseflip_is_involution():
    sign = image.ctf_filter((64, 80), 1.2, P)
    assert sign.shape == (64, 41)
    assert set(sign.unique().tolist()) == {-1., 1.}


def test_wiener_filter():
    ssnr = (0.01, [100., 10., 1., 0.1])  # SSNR at 0, 0.01, 0.02 and 0.03 1/Å and beyond.
    s, a = image.freq_grid((64, 80), 1.2)
    c = image.ctf(s, a, P)
    w = image.ctf_filter((64, 80), 1.2, P, "wiener", ssnr)
    assert torch.equal(torch.sign(w), torch.sign(c))
    assert torch.isclose(image.ring_interp(torch.tensor([0.015, 0.5]), *ssnr), torch.tensor([5.5, 0.1])).all()
    far = s > 0.03
    assert torch.allclose(w[far], c[far] / (c[far] ** 2 + 10.), rtol=1e-5)
    assert (w * c).max() < 1  # Never amplifies past full correction.


def test_normalize_batch():
    scale = torch.tensor([1., 5., 0.])[:, None, None]
    x = randn(3, 16, 16) * scale + 7
    y, stats = image.normalize(x)
    assert torch.allclose(y[:2].std(dim=(1, 2), correction=0), torch.ones(2, dtype=x.dtype))
    assert torch.allclose(y.mean(dim=(1, 2)), torch.zeros(3, dtype=x.dtype), atol=1e-12)
    assert torch.all(y[2] == 0) and stats[1].shape == (3, 1, 1)
    assert torch.allclose(image.denormalize(y, stats)[:2], x[:2])


def test_normalize_local():
    """A sliding window equalizes regions that differ in scale and offset."""
    x = randn(1, 128, 256)
    x[..., 128:] = x[..., 128:] * 10 + 3
    y, stats = image.normalize(x, window=32)
    left, right = y[..., 16:96].std(), y[..., 160:240].std()
    assert abs(left - 1) < 0.1 and abs(right - 1) < 0.1 and abs(y[..., 160:240].mean()) < 0.1
    assert torch.allclose(image.denormalize(y, stats), x)
    small, stats = image.normalize(x[..., :32, :32], window=32)  # No larger than the window.
    assert stats[1].shape == (1, 1, 1)


def test_box_mean():
    x = randn(2, 20, 30)
    m = image.box_mean(x, 5)
    assert m.shape == x.shape
    assert torch.isclose(m[1, 10, 12], x[1, 8:13, 10:15].mean())


@pytest.mark.parametrize("k", range(8))
def test_dihedral_inverse(k):
    x = randn(2, 5, 7)
    assert torch.equal(image.dihedral(image.dihedral(x, k), k, inverse=True), x)


def test_dihedral_distinct():
    x = randn(4, 4)
    assert len({tuple(image.dihedral(x, k).ravel().tolist()) for k in range(8)}) == 8


def test_ring_mean():
    ring = image.ring_index(16)
    assert ring.shape == (16, 9) and ring[0, 0] == 0 and ring[0, 8] == 8 and ring[3, 4] == 5
    assert torch.allclose(image.ring_mean(ring.double(), ring, 9), torch.arange(9.).double())


@pytest.mark.parametrize("n,tile,overlap", [(100, 32, 8), (64, 32, 0), (33, 32, 8), (20, 32, 8), (512, 128, 64)])
def test_tiles_cover(n, tile, overlap):
    starts = image.tile_starts(n, tile, overlap)
    w = image.tile_weights(n, tile, overlap).numpy()
    t = w.shape[1]
    cover = np.zeros(n)
    for s, row in zip(starts, w):
        cover[s:s + t] += row
    assert starts[0] == 0 and starts[-1] + t == n
    assert np.all(cover > 0.4)
    assert np.all(np.diff(starts) <= tile - overlap)


def test_patches_keep_edges():
    img = torch.arange(50 * 70).reshape(50, 70)
    p = image.patches(img, 32)
    assert p.shape == (6, 32, 32)
    assert p[-1][-1, -1] == img[-1, -1]


def test_preprocess_postprocess_roundtrip():
    """With an identity 'network', the output is the band-passed input."""
    img = randn(2, 96, 128, seed=1)
    apix, res = 1.0, 4.0
    sign = image.ctf_filter((96, 128), apix, P)
    x, stats, ft = preprocess(img, apix, res, corr=sign)
    assert x.shape == (2, 48, 64)
    assert torch.allclose(x.std(dim=(1, 2), correction=0), torch.ones(2, dtype=x.dtype), atol=1e-5)
    out = postprocess(x, stats, (96, 128), apix, res, filt=sign)
    s, _ = image.freq_grid((96, 128), apix)
    inband = (s > 1 / 50) & (s < 1 / 10)  # Flat part of both filters.
    assert torch.allclose(image.rfft2(out)[:, inband], image.rfft2(img)[:, inband], rtol=1e-3, atol=1e-2)
    assert image.rfft2(out)[:, s > 1 / 4.].abs().max() < 1e-3


def test_local_normalization_roundtrip():
    img = randn(1, 96, 128, seed=1)
    x, stats, _ = preprocess(img, 1.0, 4.0, window=16)
    y, stats0, _ = preprocess(img, 1.0, 4.0)
    assert stats[1].shape == x.shape
    assert torch.allclose(postprocess(x, stats, (96, 128), 1.0, 4.0), postprocess(y, stats0, (96, 128), 1.0, 4.0),
                          atol=1e-6)


def test_merge_keeps_high_frequencies():
    img = randn(1, 96, 96, seed=2)
    x, stats, ft = preprocess(img, 1.0, 4.0)
    out = postprocess(x, stats, (96, 96), 1.0, 4.0, merge_ft=ft)
    s, _ = image.freq_grid((96, 96), 1.0)
    hi = s > 1 / 3.5
    ratio = image.rfft2(out)[0, hi] / image.rfft2(img)[0, hi]
    assert ratio.imag.abs().max() < 1e-5  # Phases of the noisy image kept.
    assert torch.allclose(ratio.real, ratio.real[0], rtol=1e-4) and ratio.real[0] > 0
