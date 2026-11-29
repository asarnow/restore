# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# Signal, noise and bias estimates for denoised images, from even/odd pairs.
# See Palovcak et al. (2021), supporting information section S3.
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
# Model: M1 = S + N1 and M2 = S + N2 are the noisy half-sums, and
# D = S + Nd + B is a denoised image with residual noise Nd and bias B.
# Noise is independent between halves, so cross terms between halves
# keep only what the halves share.
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from pyem.star import Relion
from restore import image
from restore.denoise import check_ctf, denoise_tiled, pixel_size, read_mic
from restore.preprocess import preprocess
from restore.train import WINDOW, half_paths

log = logging.getLogger(__name__)

VAR_S = "restoreSignalVariance"
VAR_NN = "restoreNoiseVarianceNoisy"
VAR_ND = "restoreNoiseVarianceDenoised"
VAR_B = "restoreBiasVariance"
SNR_N = "restoreSnrNoisy"
SNR_D = "restoreSnrDenoised"


def cov(x, y):
    """Covariance of two images (eq. 14)."""
    return np.mean((x - x.mean()) * (y - y.mean()))


def ring_cov(window, apix):
    """Returns a function giving the covariance of two images in each
    Fourier ring (eq. 24), averaged over window x window patches, and the
    ring frequencies in 1/Å."""
    s, _ = image.freq_grid((window, window), 1.)
    ring = np.round(s * window).astype(int).ravel()
    keep = window // 2  # Rings beyond Nyquist are incomplete.
    count = np.bincount(ring)[:keep]

    def f(x, y):
        fx, fy = (image.rfft2(image.patches(a, window)) for a in (x, y))
        power = (fx * fy.conj()).real.mean(axis=0) / window ** 2
        return np.bincount(ring, weights=power.ravel())[:keep] / count

    return f, np.arange(keep) / (window * apix)


def variances(m1, m2, d1, d2, cov=cov):
    """var(S), var(N) of the noisy images, var(Nd) and var(B) (eqs. 15-18).

    The total variance of a pair is taken as the geometric mean of the two
    halves. var(B) follows from cov(D1, D2) = var(S + B) and
    cov(M1, D2) = var(S) + cov(S, B); the cross term is averaged over both
    assignments of the halves.
    `cov` may be any covariance estimator, e.g. one from ring_cov.
    """
    var_s = cov(m1, m2)
    var_nn = np.sqrt(cov(m1, m1) * cov(m2, m2)) - var_s
    cov_d = cov(d1, d2)
    var_nd = np.sqrt(cov(d1, d1) * cov(d2, d2)) - cov_d
    var_b = cov_d + var_s - (cov(m1, d2) + cov(m2, d1))
    return var_s, var_nn, var_nd, var_b


def measure_snr(df, model, meta, halves, **tiling):
    """Denoise the even and odd half-sums of each micrograph and estimate
    signal, noise and bias, overall and per Fourier ring.

    Returns a table with one row per micrograph, and a dict of arrays with
    the ring frequencies ('frequency', 1/Å) and the four spectral variances,
    each (micrographs, rings). Estimates are made at the model's pixel size,
    on the normalized images the network sees.
    """
    check_ctf(df, meta)
    pairs = half_paths(df, halves)
    res = meta["max_resolution"]
    rows, spectra = [], []
    for (_, row), pair in tqdm(zip(df.iterrows(), pairs), desc="Measuring", total=len(df)):
        noisy, denoised = [], []
        for path in pair:
            img, header_apix = read_mic(path)
            apix = pixel_size(row, header_apix)
            sign = image.ctf_sign(img.shape, apix, row) if meta["phaseflip"] else None
            x, _, _ = preprocess(img, apix, res, sign=sign)
            noisy.append(x.astype(np.float64))
            denoised.append(denoise_tiled(model, x, **tiling).astype(np.float64))
        v = variances(*noisy, *denoised)
        rows.append((row[Relion.MICROGRAPH_NAME],) + v + (v[0] / v[1], v[0] / v[2]))
        rcov, freq = ring_cov(WINDOW, apix * img.shape[0] / x.shape[0])
        spectra.append(variances(*noisy, *denoised, cov=rcov))
    table = pd.DataFrame(rows, columns=[Relion.MICROGRAPH_NAME, VAR_S, VAR_NN, VAR_ND, VAR_B, SNR_N, SNR_D])
    spectra = dict(zip((VAR_S, VAR_NN, VAR_ND, VAR_B), np.array(spectra).transpose(1, 0, 2)))
    return table, dict(frequency=freq, **spectra)
