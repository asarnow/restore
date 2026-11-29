# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# The preprocessing shared by training and denoising, and its inverse.
# Training data and images to be denoised must pass through the same
# function, so it is defined once, here.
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
import numpy as np
from restore import image

HIGHPASS = 1. / 200  # 1/Å. Removes ice-thickness gradients.


def preprocess(img, apix, max_resolution, sign=None):
    """Prepare image(s) for the network.

    (1) Phase-flip by multiplying the transform by `sign` (see image.ctf_sign).
    (2) Fourier-crop so the pixel size is about max_resolution / 2.
    (3) Band-pass between 1/200 Å and 1/max_resolution.
    (4) Z-score normalize each image.

    Returns the binned, normalized image(s) as float32, the standard
    deviation(s) divided out, and the transform after step (1), which
    postprocess needs for merging.
    """
    shape = img.shape[-2:]
    ft = image.rfft2(img)
    if sign is not None:
        ft = ft * sign
    shape_bin = image.binned_shape(shape, apix, max_resolution)
    apix_bin = tuple(apix * n / m for n, m in zip(shape, shape_bin))
    s, _ = image.freq_grid(shape_bin, apix_bin)
    ft_bin = image.fourier_crop(ft, shape, shape_bin) * image.bandpass(s, HIGHPASS, 1. / max_resolution)
    x, sigma = image.normalize(image.irfft2(ft_bin, shape_bin))
    return x.astype(np.float32), sigma, ft


def postprocess(x, sigma, shape, apix, max_resolution, width=2., sign=None, merge_ft=None):
    """Return denoised image(s) to the original sampling and intensity scale.

    The transform is zero-padded to `shape`. That leaves a sharp edge at the
    Nyquist frequency of the binned image, which rings in real space, so a
    soft low-pass is applied that decays over the band from
    1/(max_resolution + width) to 1/max_resolution (width in Å).

    If `merge_ft` is given (the transform of the noisy image), it fills the
    frequencies above the low-pass instead of zeros, scaled so that amplitudes
    match across the transition band.

    If `sign` is given, the phase flip is undone.
    """
    ft = image.fourier_pad(image.rfft2(x * sigma), x.shape[-2:], shape)
    s, _ = image.freq_grid(tuple(shape), apix)
    w = image.soft_lowpass(s, 1. / (max_resolution + width), 1. / max_resolution)
    if merge_ft is not None:
        band = (w > 0) & (w < 1)
        scale = np.abs(ft[..., band]).std() / np.abs(merge_ft[..., band]).std()
        ft = ft * w + merge_ft * (scale * (1. - w))
    else:
        ft = ft * w
    if sign is not None:
        ft = ft * sign
    return image.irfft2(ft, shape).astype(np.float32)
