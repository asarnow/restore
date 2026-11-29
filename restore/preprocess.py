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
from restore import image

HIGHPASS = 1. / 200  # 1/Å. Removes ice-thickness gradients.


def preprocess(img, apix, max_resolution, corr=None, window=0):
    """Prepare image(s) for the network.

    (1) Correct the CTF by multiplying the transform by `corr` (see
        image.ctf_filter).
    (2) Fourier-crop so the pixel size is about max_resolution / 2.
    (3) Band-pass between 1/200 Å and 1/max_resolution.
    (4) Z-score normalize each image, over a sliding window if `window` is
        given (see image.normalize).

    `img` is (n, ny, nx). Returns the binned, normalized images, the
    statistics removed in step (4), and the transform after step (1), which
    postprocess needs for merging.
    """
    shape = img.shape[-2:]
    ft = image.rfft2(img)
    if corr is not None:
        ft = ft * corr
    shape_bin = image.binned_shape(shape, apix, max_resolution)
    apix_bin = tuple(apix * n / m for n, m in zip(shape, shape_bin))
    s, _ = image.freq_grid(shape_bin, apix_bin, img.device)
    ft_bin = image.fourier_crop(ft, shape, shape_bin) * image.bandpass(s, HIGHPASS, 1. / max_resolution)
    x, stats = image.normalize(image.irfft2(ft_bin, shape_bin), window)
    return x, stats, ft


def postprocess(x, stats, shape, apix, max_resolution, width=2., filt=None, merge_ft=None):
    """Return denoised image(s) to the original sampling and intensity scale.

    The transform is zero-padded to `shape`. That leaves a sharp edge at the
    Nyquist frequency of the binned image, which rings in real space, so a
    soft low-pass is applied that decays over the band from
    1/(max_resolution + width) to 1/max_resolution (width in Å).

    If `merge_ft` is given (the transform of the noisy image), it fills the
    frequencies above the low-pass instead of zeros, scaled so that amplitudes
    match across the transition band.

    `filt` is a final real Fourier filter: the CTF sign to undo a phase flip,
    or a deconvolution filter.
    """
    ft = image.fourier_pad(image.rfft2(image.denormalize(x, stats)), x.shape[-2:], shape)
    s, _ = image.freq_grid(shape, apix, x.device)
    w = image.soft_lowpass(s, 1. / (max_resolution + width), 1. / max_resolution)
    if merge_ft is not None:
        band = (w > 0) & (w < 1)
        scale = ft[..., band].abs().std() / merge_ft[..., band].abs().std()
        ft = ft * w + merge_ft * (scale * (1. - w))
    else:
        ft = ft * w
    if filt is not None:
        ft = ft * filt
    return image.irfft2(ft, shape)
