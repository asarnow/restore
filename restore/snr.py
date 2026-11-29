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
import pandas as pd
import torch
from tqdm import tqdm
from pyem.star import Relion
from restore import image
from restore.denoise import check_ctf, denoise_tiled, filters, norm_window, pixel_size, prefetch
from restore.preprocess import preprocess
from restore.train import WINDOW, half_paths, read_pair

log = logging.getLogger(__name__)

VAR_S = "restoreSignalVariance"
VAR_NN = "restoreNoiseVarianceNoisy"
VAR_ND = "restoreNoiseVarianceDenoised"
VAR_B = "restoreBiasVariance"
SNR_N = "restoreSnrNoisy"
SNR_D = "restoreSnrDenoised"
SER = "restoreSignalToError"
VARIANCES = (VAR_S, VAR_NN, VAR_ND, VAR_B)


def cov(x, y):
    """Covariance of two images (eq. 14)."""
    return ((x - x.mean()) * (y - y.mean())).mean()


def ring_cov(window, apix, device="cpu"):
    """Returns a function giving the covariance of two images in each
    Fourier ring (eq. 24), averaged over window x window patches, and the
    ring frequencies in 1/Å."""
    ring = image.ring_index(window, device)
    keep = window // 2  # Rings beyond Nyquist are incomplete.

    def f(x, y):
        fx, fy = (image.rfft2(image.patches(a, window)) for a in (x, y))
        power = (fx * fy.conj()).real.mean(dim=0) / window ** 2
        return image.ring_mean(power, ring, keep)

    return f, torch.arange(keep) / (window * apix)


def variances(m1, m2, d1, d2, cov=cov):
    """var(S), var(N) of the noisy images, var(Nd) and var(B) (eqs. 15-18).

    The total variance of a pair is taken as the geometric mean of the two
    halves. var(B) follows from cov(D1, D2) = var(S + B) and
    cov(M1, D2) = var(S) + cov(S, B); the cross term is averaged over both
    assignments of the halves. var(Nd) + var(B) is the mean squared error of
    a denoised image against the unknown signal.
    `cov` may be any covariance estimator, e.g. one from ring_cov.
    """
    var_s = cov(m1, m2)
    var_nn = (cov(m1, m1) * cov(m2, m2)).sqrt() - var_s
    cov_d = cov(d1, d2)
    var_nd = (cov(d1, d1) * cov(d2, d2)).sqrt() - cov_d
    var_b = cov_d + var_s - (cov(m1, d2) + cov(m2, d1))
    return var_s, var_nn, var_nd, var_b


def measure_snr(df, model, meta, halves, deconvolve=False, tile=512, overlap=64, batch_size=4,
                **kwargs):
    """Denoise the even and odd half-sums of each micrograph and estimate
    signal, noise and bias, overall and per Fourier ring.

    Returns a table with one row per micrograph, and a dict of arrays with
    the ring frequencies ('frequency', 1/Å) and the four spectral variances,
    each (micrographs, rings). Estimates are made at the model's pixel size
    on the band-passed input, whatever normalization the model uses, and
    are given as fractions of the variance of a noisy half-sum, so that
    models and micrographs can be compared. With `deconvolve`, noisy
    and denoised images are compared after deconvolution (see
    denoise.filters). Keyword arguments go to denoise_batch.
    """
    check_ctf(df, meta, deconvolve=deconvolve)
    pairs = half_paths(df, halves)
    res = meta["max_resolution"]
    device = next(model.parameters()).device
    rows, spectra = [], []
    images = tqdm(zip(df.iterrows(), prefetch(read_pair, pairs)), desc="Measuring", total=len(df))
    for (_, row), (x, header_apix) in images:
        apix = pixel_size(row, header_apix)
        p = image.ctf_params(row) if meta["ctf"] != "none" else None
        shape = x.shape[-2:]
        pre, _ = filters(meta, shape, apix, p, device)
        x, stats, _ = preprocess(torch.from_numpy(x).to(device), apix, res, corr=pre,
                                 window=norm_window(meta))
        apix_bin = tuple(apix * n / m for n, m in zip(shape, x.shape[-2:]))
        d = torch.stack([denoise_tiled(model, h, tile, overlap, batch_size, **kwargs) for h in x])
        noisy, denoised = (image.denormalize(a, stats) for a in (x, d))
        if deconvolve:
            w = image.ctf_filter(x.shape[-2:], apix_bin, p, "wiener", meta["ssnr"], device).abs()
            noisy, denoised = (image.irfft2(image.rfft2(a) * w, a.shape[-2:]) for a in (noisy, denoised))
        v = torch.stack(variances(*noisy, *denoised))
        total = v[0] + v[1]  # Variance of a noisy half-sum: the unit of every variance reported.
        v = (v / total).tolist()
        rows.append([row[Relion.MICROGRAPH_NAME]] + v + [v[0] / v[1], v[0] / v[2], v[0] / (v[2] + v[3])])
        rcov, freq = ring_cov(WINDOW, apix_bin[0], device)
        spectra.append((torch.stack(variances(*noisy, *denoised, cov=rcov)) / total).cpu())
    table = pd.DataFrame(rows, columns=[Relion.MICROGRAPH_NAME, *VARIANCES, SNR_N, SNR_D, SER])
    spectra = dict(zip(VARIANCES, torch.stack(spectra).transpose(0, 1).numpy()))
    return table, dict(frequency=freq.numpy(), **spectra)
