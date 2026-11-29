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
#   Images are (..., ny, nx) arrays; leading axes are batch axes.
#   Fourier transforms are scipy.fft.rfft2 half-transforms, (..., ny, nx//2+1).
#   Spatial frequencies are in 1/Å, pixel sizes (apix) in Å/pixel.
import os
import numpy as np
from functools import lru_cache
from scipy import fft
from pyem import ctf
from pyem.star import Relion

# scipy.fft threads: the cores this process may use, which under SLURM is
# the allocation and not the whole node.
WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def rfft2(x):
    return fft.rfft2(x, workers=WORKERS)


def irfft2(ft, shape):
    """Inverse of rfft2. The real-space shape is required because nx//2+1
    does not determine nx."""
    return fft.irfft2(ft, s=shape, workers=WORKERS)


@lru_cache(maxsize=4)
def freq_grid(shape, apix):
    """Spatial frequency magnitude (1/Å) and angle (rad, from the x-axis) for
    the rfft2 of an image with this shape. `apix` may be a (y, x) pair.
    The result is cached: callers must not modify it."""
    ay, ax = np.broadcast_to(apix, 2)
    x, y = np.meshgrid(fft.rfftfreq(shape[1], d=ax), fft.fftfreq(shape[0], d=ay))
    s = np.hypot(x, y)
    a = np.arctan2(y, x)
    return s, a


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
    return np.concatenate((top, bottom), axis=-2) * scale


def fourier_pad(ft, shape, new_shape):
    """Upsample by zero-padding an rfft2; the inverse of fourier_crop."""
    if tuple(new_shape) == tuple(shape):
        return ft
    my, mx = shape
    out = np.zeros(ft.shape[:-2] + (new_shape[0], new_shape[1] // 2 + 1), dtype=ft.dtype)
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
    x = np.clip(x, 0., 1.)
    return x ** 3 * (x * (x * 6. - 15.) + 10.)


def soft_lowpass(s, f1, f2):
    """Low-pass that is 1 below f1 and decays smoothly to 0 at f2 (1/Å)."""
    return 1. - smoothstep((s - f1) / (f2 - f1))


def has_ctf(df):
    """True if a STAR table or row carries the fields needed for the CTF."""
    return all(f in df for f in Relion.DEFOCUS + [Relion.VOLTAGE, Relion.AC, Relion.CS])


def ctf_sign(shape, apix, row):
    """Sign of the CTF (+1 or -1) on the rfft2 grid of an image, from one STAR
    row. Multiplying a transform by this array phase-flips the image; doing it
    twice restores the original."""
    s, a = freq_grid(tuple(shape), apix)
    # lp=0: a non-zero lp makes eval_ctf modify the frequency grid in place.
    c = ctf.eval_ctf(s, a,
                     float(row[Relion.DEFOCUSU]), float(row[Relion.DEFOCUSV]),
                     float(row.get(Relion.DEFOCUSANGLE, 0.)),
                     float(row.get(Relion.PHASESHIFT, 0.)),
                     float(row[Relion.VOLTAGE]), float(row[Relion.AC]),
                     float(row[Relion.CS]), bf=0, lp=0)
    return np.where(c < 0, -1., 1.).astype(np.float32)


def normalize(x):
    """Z-score each image over its last two axes.
    Returns the normalized array and the standard deviation(s) removed."""
    mu = x.mean(axis=(-2, -1), keepdims=True)
    sigma = x.std(axis=(-2, -1), keepdims=True)
    sigma = np.where(sigma > 0, sigma, 1.)  # Constant images stay zero.
    return (x - mu) / sigma, sigma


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
    ramp = smoothstep((np.arange(t) - overlap / 4. + 0.5) / max(overlap / 2., 1.))
    w = np.ones((len(starts), t))
    w[1:] *= ramp  # Left edge is interior for every tile but the first.
    w[:-1] *= ramp[::-1]
    return w


def patches(img, window):
    """Non-overlapping (except at the far edges) square patches of an image,
    as an (n, window, window) array."""
    ys = tile_starts(img.shape[0], window)
    xs = tile_starts(img.shape[1], window)
    return np.array([img[y:y + window, x:x + window] for y in ys for x in xs])
