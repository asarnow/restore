# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# Denoising of micrographs and particle stacks with a trained network.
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
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import mrcfile
import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
from pyem import star
from pyem.star import Relion, UCSF
from restore import image
from restore.preprocess import preprocess, postprocess

log = logging.getLogger(__name__)


def forward(model, x):
    """One forward pass over (n, ny, nx) images. Images are reflect-padded to
    the multiple of model.stride the network needs and cropped afterwards."""
    ny, nx = x.shape[-2:]
    py, px = -ny % model.stride, -nx % model.stride
    t = F.pad(x[:, None], (px // 2, px - px // 2, py // 2, py - py // 2), mode="reflect")
    return model(t)[:, 0, py // 2:py // 2 + ny, px // 2:px // 2 + nx].float()


def denoise_batch(model, x, amp=False, tta=False):
    """Denoise an (n, ny, nx) tensor on the model's device in one batch.

    `amp` runs the network in half precision on CUDA. `tta` averages the
    results for the 8 rotations and reflections of the input, which costs 8
    forward passes.
    """
    amp = amp and x.device.type == "cuda"
    with torch.inference_mode(), torch.autocast(x.device.type, enabled=amp):
        if not tta:
            return forward(model, x)
        return sum(image.dihedral(forward(model, image.dihedral(x, k)), k, inverse=True)
                   for k in range(8)) / 8.


def denoise_stack(model, x, batch_size=16, **kwargs):
    """Denoise an (n, ny, nx) tensor, batch_size images at a time."""
    return torch.cat([denoise_batch(model, x[i:i + batch_size], **kwargs)
                      for i in range(0, len(x), batch_size)])


def denoise_tiled(model, img, tile=512, overlap=64, batch_size=4, **kwargs):
    """Denoise one image as overlapping tiles, so that GPU memory depends on
    the tile size and not the image size. Tiles are blended with the weights
    of image.tile_weights. tile=0 denoises the image whole."""
    if not tile or all(n <= tile for n in img.shape):
        return denoise_batch(model, img[None], **kwargs)[0]
    ys, xs = (image.tile_starts(n, tile, overlap) for n in img.shape)
    wy, wx = (image.tile_weights(n, tile, overlap).to(img.device) for n in img.shape)
    ty, tx = wy.shape[1], wx.shape[1]
    tiles = torch.stack([img[y:y + ty, x:x + tx] for y in ys for x in xs])
    tiles = denoise_stack(model, tiles, batch_size, **kwargs).reshape(len(ys), len(xs), ty, tx)
    out, norm = torch.zeros_like(img), torch.zeros_like(img)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            w = torch.outer(wy[i], wx[j])
            out[y:y + ty, x:x + tx] += w * tiles[i, j]
            norm[y:y + ty, x:x + tx] += w
    return out / norm


def read_mic(path):
    """Read a micrograph. Returns the image and the header pixel size (Å),
    which is 0 if the header does not record one."""
    with mrcfile.open(path, permissive=True) as mrc:
        return np.array(mrc.data, dtype=np.float32), float(mrc.voxel_size.x)


def write_mic(path, img, apix, dtype=np.float32):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(img, dtype=dtype))
        mrc.voxel_size = apix


def prefetch(fn, items, ahead=2):
    """Yield fn(item) for each item in order, computing up to `ahead` results
    in a background thread so that reading files overlaps with GPU work."""
    with ThreadPoolExecutor(1) as pool:
        pending = deque()
        for item in items:
            pending.append(pool.submit(fn, item))
            if len(pending) > ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def output_paths(paths, outdir):
    """Map input files to files of the same name in `outdir`.
    Raises before anything is written if two inputs would collide, or if an
    output would overwrite an input."""
    out = {p: os.path.join(outdir, os.path.basename(p)) for p in dict.fromkeys(paths)}
    if len(set(out.values())) < len(out):
        raise ValueError("Input files in different directories share a name; "
                         "their outputs would overwrite each other")
    for p, o in out.items():
        if os.path.exists(o) and os.path.samefile(p, o):
            raise ValueError(f"Output would overwrite input {p}; choose another output directory")
    return out


def pixel_size(df, header_apix=0.):
    """Pixel size (Å) from the STAR file, else from the image header."""
    apix = star.calculate_apix(df)
    if apix is None or not np.isfinite(apix):
        apix = header_apix
    if not apix > 0:
        raise ValueError("No pixel size in the STAR file or the image header")
    return float(apix)


def check_ctf(df, meta, flip_back=False, deconvolve=False):
    """Fail before any work if the model's CTF correction cannot be applied
    or the requested output filter does not fit it."""
    if meta["ctf"] != "none" and not image.has_ctf(df):
        raise ValueError("This model was trained on CTF-corrected images, "
                         "but the STAR file has no CTF parameters")
    if (flip_back or deconvolve) and meta["ctf"] != "flip":
        raise ValueError("--flip-back and --deconvolve need a model trained on phase-flipped "
                         f"images; this one was trained with CTF correction '{meta['ctf']}'")
    if flip_back and deconvolve:
        raise ValueError("--flip-back and --deconvolve cannot be combined")
    if deconvolve and not meta.get("ssnr"):
        raise ValueError("This model records no SSNR curve, which --deconvolve needs")


def filters(meta, shape, apix, p, device, flip_back=False, deconvolve=False):
    """Fourier filters applied before and after the network for images with
    CTF parameters `p` (see image.ctf_params); either may be None.

    Before: the CTF correction the model was trained with. After: the CTF
    sign again for `flip_back`, or for `deconvolve` the magnitude of the
    Wiener filter, which turns a phase-flipped image into a deconvolved one.
    """
    if meta["ctf"] == "none":
        return None, None
    pre = image.ctf_filter(shape, apix, p, meta["ctf"], meta.get("ssnr"), device)
    post = pre if flip_back else None
    if deconvolve:
        post = image.ctf_filter(shape, apix, p, "wiener", meta["ssnr"], device).abs()
    return pre, post


def norm_window(meta):
    """Sliding-window size for image.normalize; 0 for whole-image z-scores."""
    return meta["window"] if meta["norm"] == "local" else 0


def restore_image(model, meta, img, apix, p=None, flip_back=False, deconvolve=False,
                  merge=False, width=2., tile=512, overlap=64, batch_size=4, **kwargs):
    """Preprocess, denoise and postprocess one micrograph (see preprocess.py).
    `img` is a (ny, nx) tensor on the model's device and `p` its CTF
    parameters. Keyword arguments go to denoise_batch."""
    res = meta["max_resolution"]
    pre, post = filters(meta, img.shape, apix, p, img.device, flip_back, deconvolve)
    x, stats, ft = preprocess(img[None], apix, res, corr=pre, window=norm_window(meta))
    x = denoise_tiled(model, x[0], tile, overlap, batch_size, **kwargs)[None]
    return postprocess(x, stats, img.shape, apix, res, width=width, filt=post,
                       merge_ft=ft if merge else None)[0]


def denoise_micrographs(df, model, meta, outdir, halves=None, float16=False, **kwargs):
    """Denoise every micrograph in a STAR table into `outdir`.

    With `halves` (see train.half_paths), the even and odd half-sums are
    denoised separately and added, so the network sees images at the dose it
    was trained on. Keyword arguments go to restore_image.
    Returns a copy of the table that points at the denoised images.
    """
    from restore.train import half_paths
    check_ctf(df, meta, kwargs.get("flip_back"), kwargs.get("deconvolve"))
    out = output_paths(df[Relion.MICROGRAPH_NAME], outdir)
    inputs = half_paths(df, halves) if halves else [(m,) for m in df[Relion.MICROGRAPH_NAME]]
    os.makedirs(outdir, exist_ok=True)
    device = next(model.parameters()).device
    images = prefetch(lambda paths: [read_mic(p) for p in paths], inputs)
    with ThreadPoolExecutor(1) as writer:
        writes = []
        rows = tqdm(zip(df.iterrows(), images), desc="Denoising", total=len(df))
        for (_, row), imgs in rows:
            apix = pixel_size(row, imgs[0][1])
            p = image.ctf_params(row) if meta["ctf"] != "none" else None
            new = sum(restore_image(model, meta, torch.from_numpy(img).to(device), apix, p, **kwargs)
                      for img, _ in imgs)
            writes.append(writer.submit(write_mic, out[row[Relion.MICROGRAPH_NAME]], new.cpu().numpy(),
                                        apix, np.float16 if float16 else np.float32))
        for w in writes:
            w.result()
    df = df.copy()
    df[Relion.MICROGRAPH_NAME] = df[Relion.MICROGRAPH_NAME].map(out)
    return df


def denoise_particles(df, model, meta, outdir, flip_back=False, deconvolve=False, width=2.,
                      batch_size=64, chunk=256, float16=False, **kwargs):
    """Denoise the particles of a STAR table, one box at a time.

    Each particle is CTF-corrected with its own parameters, Fourier-cropped
    to the model's pixel size, denoised and returned to its original box
    size. Stacks are read and written `chunk` particles at a time through
    memory maps, so memory use does not depend on the size of the data set.
    Keyword arguments go to denoise_batch.

    Each output stack holds only the particles the table refers to, in table
    order. Returns a copy of the table that points at the new stacks.
    """
    if UCSF.IMAGE_PATH not in df:
        raise ValueError("STAR file has no particle images (rlnImageName)")
    check_ctf(df, meta, flip_back, deconvolve)
    out = output_paths(df[UCSF.IMAGE_PATH], outdir)
    os.makedirs(outdir, exist_ok=True)
    res = meta["max_resolution"]
    device = next(model.parameters()).device
    df = df.copy()
    pbar = tqdm(desc="Denoising", total=len(df), unit="ptcl")
    for path, group in df.groupby(UCSF.IMAGE_PATH, sort=False):
        with mrcfile.mmap(path, permissive=True) as src:
            stack = src.data if src.data.ndim == 3 else src.data[None]
            apix = pixel_size(group, float(src.voxel_size.x))
            shape = stack.shape[-2:]
            with mrcfile.new_mmap(out[path], shape=(len(group),) + shape,
                                  mrc_mode=12 if float16 else 2, overwrite=True) as dst:
                for i in range(0, len(group), chunk):
                    rows = group.iloc[i:i + chunk]
                    imgs = np.array(stack[rows[UCSF.IMAGE_INDEX].to_numpy()], dtype=np.float32)
                    p = image.ctf_params(rows) if meta["ctf"] != "none" else None
                    pre, post = filters(meta, shape, apix, p, device, flip_back, deconvolve)
                    x, stats, _ = preprocess(torch.from_numpy(imgs).to(device), apix, res,
                                             corr=pre, window=norm_window(meta))
                    x = denoise_stack(model, x, batch_size, **kwargs)
                    new = postprocess(x, stats, shape, apix, res, width=width, filt=post)
                    dst.data[i:i + len(rows)] = new.cpu().numpy()
                    pbar.update(len(rows))
                dst.voxel_size = apix
                dst.set_image_stack()
        df.loc[group.index, UCSF.IMAGE_INDEX] = np.arange(len(group))
    pbar.close()
    df[UCSF.IMAGE_PATH] = df[UCSF.IMAGE_PATH].map(out)
    return df
