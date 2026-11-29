# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# Image operations for restore: Fourier resampling, filters, CTF sign,
# normalization and tiling.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
# Conventions used throughout:
#   Images are (..., ny, nx) float32 torch tensors on any device; leading
#   axes are batch axes.
#   Fourier transforms are torch.fft.rfft2 half-transforms, (..., ny, nx//2+1).
#   Spatial frequencies are in 1/Å, pixel sizes (apix) in Å/pixel.
import os
import numpy as np
import pandas as pd
import torch
from functools import lru_cache
from torch.nn import functional as F
from pyem.star import Relion

# Columns of the arrays returned by ctf_params, in the argument order of
# pyem.ctf.eval_ctf: defocus U and V (Å), astigmatism angle and phase shift
# (degrees), voltage (kV), amplitude contrast and spherical aberration (mm).
CTF_FIELDS = Relion.DEFOCUS + [Relion.DEFOCUSANGLE, Relion.PHASESHIFT,
                               Relion.VOLTAGE, Relion.AC, Relion.CS]
CTF_MODES = ("flip", "wiener", "none")


def threads():
    """Cores this process may use, which under SLURM is the allocation and
    not the whole node."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def rfft2(x):
    return torch.fft.rfft2(x)


def irfft2(ft, shape):
    """Inverse of rfft2. The real-space shape is required because nx//2+1
    does not determine nx."""
    return torch.fft.irfft2(ft, s=tuple(shape))


@lru_cache(maxsize=8)
def _freq_grid(shape, apix, device):
    ay, ax = np.broadcast_to(apix, 2)
    y = torch.fft.fftfreq(shape[0], d=float(ay), device=device)[:, None]
    x = torch.fft.rfftfreq(shape[1], d=float(ax), device=device)[None, :]
    return torch.hypot(x, y), torch.atan2(y, x)


def freq_grid(shape, apix, device="cpu"):
    """Spatial frequency magnitude (1/Å) and angle (rad, from the x-axis) for
    the rfft2 of an image with this shape. `apix` may be a (y, x) pair.
    The result is cached: callers must not modify it."""
    apix = tuple(float(a) for a in apix) if np.ndim(apix) else float(apix)
    return _freq_grid(tuple(shape), apix, str(device))


def binned_shape(shape, apix, max_resolution):
    """Even image shape whose Nyquist frequency is at least 1/max_resolution,
    i.e. pixel size at most max_resolution / 2. Never larger than `shape`."""
    return tuple(min(n, 2 * int(np.ceil(n * apix / max_resolution))) for n in shape)


def fourier_crop(ft, shape, new_shape):
    """Downsample by cropping an rfft2. `shape` and `new_shape` are the
    real-space shapes before and after. Intensities keep their scale."""
    if tuple(new_shape) == tuple(shape):
        return ft
    my, mx = new_shape
    top = ft[..., :my // 2, :mx // 2 + 1]
    bottom = ft[..., shape[0] - my // 2:, :mx // 2 + 1]
    scale = (my * mx) / (shape[0] * shape[1])  # Scaling! FFT is unnormalized.
    return torch.cat((top, bottom), dim=-2) * scale


def fourier_pad(ft, shape, new_shape):
    """Upsample by zero-padding an rfft2; the inverse of fourier_crop."""
    if tuple(new_shape) == tuple(shape):
        return ft
    my, mx = shape
    out = ft.new_zeros(ft.shape[:-2] + (new_shape[0], new_shape[1] // 2 + 1))
    scale = (new_shape[0] * new_shape[1]) / (my * mx)
    out[..., :my // 2, :mx // 2 + 1] = ft[..., :my // 2, :] * scale
    out[..., new_shape[0] - my // 2:, :mx // 2 + 1] = ft[..., my // 2:, :] * scale
    return out


def bandpass(s, lo, hi, order=5):
    """Butterworth band-pass: 0 at DC, 1 between `lo` and `hi` (1/Å)."""
    hp = 1. - 1. / (1. + (s / lo) ** (2 * order))
    lp = 1. / (1. + (s / hi) ** (2 * order))
    return hp * lp


def smoothstep(x):
    """5th-order smooth step from 0 (x <= 0) to 1 (x >= 1)."""
    x = x.clip(0., 1.)
    return x ** 3 * (x * (x * 6. - 15.) + 10.)


def soft_lowpass(s, f1, f2):
    """Low-pass that is 1 below f1 and decays smoothly to 0 at f2 (1/Å)."""
    return 1. - smoothstep((s - f1) / (f2 - f1))


def has_ctf(df):
    """True if a STAR table or row carries the fields needed for the CTF."""
    return all(f in df for f in Relion.DEFOCUS + [Relion.VOLTAGE, Relion.AC, Relion.CS])


def ctf_params(df):
    """CTF parameters of a STAR table (n, 7) or row (7,), as float32 in the
    order of CTF_FIELDS. Astigmatism angle and phase shift default to 0."""
    table = pd.DataFrame([df]) if isinstance(df, pd.Series) else df
    p = np.stack([table[f].to_numpy(dtype=np.float32) if f in table
                  else np.zeros(len(table), dtype=np.float32) for f in CTF_FIELDS], axis=1)
    return p[0] if isinstance(df, pd.Series) else p


def ctf(s, a, p):
    """Contrast transfer function on the grid (s, a) of freq_grid.

    `p` holds the parameters of ctf_params, (7,) for one CTF or (n, 7) for a
    batch, giving (ny, nx) or (n, ny, nx). The sign convention is that of
    pyem.ctf.eval_ctf: positive defocus is underfocus and the CTF is negative
    at low frequency.
    """
    p = torch.as_tensor(p, dtype=s.dtype, device=s.device)[..., None, None, :]
    def1, def2, angast, phase, kv, ac, cs = p.unbind(-1)
    kv = kv * 1e3  # V
    cs = cs * 1e7  # Å
    lamb = 12.2643247 / torch.sqrt(kv * (1. + kv * 0.978466e-6))  # Å
    dz = -0.5 * (def1 + def2) - 0.5 * (def1 - def2) * torch.cos(2 * (a - torch.deg2rad(angast)))
    gamma = np.pi * lamb * dz * s ** 2 + np.pi / 2 * cs * lamb ** 3 * s ** 4 - torch.deg2rad(phase)
    return -(torch.sqrt(1 - ac ** 2) * torch.sin(gamma) - ac * torch.cos(gamma))


def ring_interp(s, step, values):
    """Linear interpolation at frequencies `s` of a curve sampled at
    0, step, 2 * step, ...; constant beyond the last sample."""
    v = torch.as_tensor(values, dtype=s.dtype, device=s.device)
    i = (s / step).clip(max=len(v) - 1)
    lo = i.floor().long()
    hi = (lo + 1).clip(max=len(v) - 1)
    return torch.lerp(v[lo], v[hi], i - lo)


def ctf_filter(shape, apix, p, mode="flip", ssnr=None, device="cpu"):
    """Real filter on the rfft2 grid that corrects the CTF of an image.

    'flip' is the sign of the CTF (+1 or -1): multiplying a transform by it
    phase-flips the image, and doing so twice restores the original.
    'wiener' is CTF / (CTF^2 + 1 / SSNR), with `ssnr` a (step, values) curve
    as estimated by train.estimate_ssnr.
    """
    s, a = freq_grid(shape, apix, device)
    c = ctf(s, a, p)
    if mode == "flip":
        return torch.where(c < 0, -1., 1.)
    if mode == "wiener":
        return c / (c ** 2 + 1. / ring_interp(s, *ssnr))
    raise ValueError(f"Unknown CTF correction '{mode}'")


def ring_index(window, device="cpu"):
    """Ring number (rounded radius in Fourier pixels) of every element of the
    rfft2 of a window x window image."""
    s, _ = freq_grid((window, window), 1., device)
    return (s * window).round().long()


def ring_mean(x, ring, n):
    """Mean of x (ny, nx//2+1) over each of the first n rings of ring_index."""
    total = torch.bincount(ring.ravel(), weights=x.ravel(), minlength=n)[:n]
    return total / torch.bincount(ring.ravel(), minlength=n)[:n]


def box_mean(x, window):
    """Mean over a window x window box around every pixel, reflecting the
    image at its borders."""
    lo = window // 2
    x = F.pad(x[None], (lo, window - 1 - lo, lo, window - 1 - lo), mode="reflect")
    return F.avg_pool2d(F.avg_pool2d(x, (window, 1), stride=1), (1, window), stride=1)[0]


def normalize(x, window=0):
    """Z-score images over their last two axes (x is (n, ny, nx)).

    With `window`, the mean and standard deviation are those of a sliding
    window x window box, so every region is scaled by its own statistics.
    Images no larger than the window are z-scored whole.
    Returns the normalized images and the (mean, standard deviation) removed.
    """
    if window and min(x.shape[-2:]) > window:
        mu = box_mean(x, window)
        sigma = box_mean((x - mu) ** 2, window).sqrt()
    else:
        mu = x.mean(dim=(-2, -1), keepdim=True)
        sigma = ((x - mu) ** 2).mean(dim=(-2, -1), keepdim=True).sqrt()
    sigma = torch.where(sigma > 0, sigma, 1.)  # Constant images stay zero.
    return (x - mu) / sigma, (mu, sigma)


def denormalize(x, stats):
    """Inverse of normalize."""
    mu, sigma = stats
    return x * sigma + mu


def dihedral(x, k, inverse=False):
    """One of the 8 rotations and reflections of the square, k in 0..7:
    k % 4 quarter turns, then a flip of the last axis if k >= 4."""
    if inverse:
        x = x.flip(-1) if k >= 4 else x
        return torch.rot90(x, -(k % 4), dims=(-2, -1))
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return x.flip(-1) if k >= 4 else x


def tile_starts(n, tile, overlap=0):
    """Start offsets of tiles of length `tile` covering [0, n), each
    overlapping the next by at least `overlap`. The last tile is aligned to
    the end, so nothing is dropped and nothing is padded."""
    if n <= tile:
        return np.array([0])
    starts = np.arange(0, n - tile, tile - overlap)
    return np.append(starts, n - tile)


def tile_weights(n, tile, overlap):
    """Blending weights, one row per tile from tile_starts.

    A tile's weight is 0 within overlap/4 of an interior edge, rises smoothly
    over the next overlap/2, and is 1 elsewhere. At the image border the
    weight stays 1. Pixels a tile predicts with truncated context therefore
    count least, and for networks with a receptive field radius under
    overlap/4 the tiled result equals the untiled one exactly.
    """
    starts = tile_starts(n, tile, overlap)
    t = min(n, tile)
    ramp = smoothstep((torch.arange(t) - overlap / 4. + 0.5) / max(overlap / 2., 1.))
    w = torch.ones((len(starts), t))
    w[1:] *= ramp  # Left edge is interior for every tile but the first.
    w[:-1] *= ramp.flip(0)
    return w


def patches(img, window):
    """Non-overlapping (except at the far edges) square patches of an image,
    as an (n, window, window) tensor."""
    ys = tile_starts(img.shape[0], window)
    xs = tile_starts(img.shape[1], window)
    return torch.stack([img[y:y + window, x:x + window] for y in ys for x in xs])
