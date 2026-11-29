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


def denoise_batch(model, x):
    """Denoise an (n, ny, nx) float32 array in one forward pass.
    Images are reflect-padded to the multiple of model.stride the network
    needs and cropped again afterwards."""
    device = next(model.parameters()).device
    ny, nx = x.shape[-2:]
    py, px = -ny % model.stride, -nx % model.stride
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device)[:, None]
    t = F.pad(t, (px // 2, px - px // 2, py // 2, py - py // 2), mode="reflect")
    with torch.inference_mode():
        t = model(t)
    return t[:, 0, py // 2:py // 2 + ny, px // 2:px // 2 + nx].cpu().numpy()


def denoise_stack(model, x, batch_size=16):
    """Denoise an (n, ny, nx) array, batch_size images at a time."""
    return np.concatenate([denoise_batch(model, x[i:i + batch_size])
                           for i in range(0, len(x), batch_size)])


def denoise_tiled(model, img, tile=512, overlap=64, batch_size=4):
    """Denoise one image as overlapping tiles, so that GPU memory depends on
    the tile size and not the image size. Tiles are blended with the weights
    of image.tile_weights. tile=0 denoises the image whole."""
    if not tile or all(n <= tile for n in img.shape):
        return denoise_batch(model, img[None])[0]
    ys, xs = (image.tile_starts(n, tile, overlap) for n in img.shape)
    wy, wx = (image.tile_weights(n, tile, overlap) for n in img.shape)
    ty, tx = wy.shape[1], wx.shape[1]
    tiles = np.array([img[y:y + ty, x:x + tx] for y in ys for x in xs])
    tiles = denoise_stack(model, tiles, batch_size).reshape(len(ys), len(xs), ty, tx)
    out = np.zeros(img.shape, dtype=np.float64)
    norm = np.zeros(img.shape, dtype=np.float64)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            w = np.outer(wy[i], wx[j])
            out[y:y + ty, x:x + tx] += w * tiles[i, j]
            norm[y:y + ty, x:x + tx] += w
    return (out / norm).astype(np.float32)


def read_mic(path):
    """Read a micrograph. Returns the image and the header pixel size (Å),
    which is 0 if the header does not record one."""
    with mrcfile.open(path, permissive=True) as mrc:
        return np.array(mrc.data, dtype=np.float32), float(mrc.voxel_size.x)


def write_mic(path, img, apix):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(img, dtype=np.float32))
        mrc.voxel_size = apix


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


def check_ctf(df, meta):
    """Models trained on phase-flipped images need CTF parameters."""
    if meta["phaseflip"] and not image.has_ctf(df):
        raise ValueError("This model was trained on phase-flipped images, "
                         "but the STAR file has no CTF parameters")


def restore_image(model, meta, img, apix, sign=None, flip_back=False, merge=False,
                  width=2., **tiling):
    """Preprocess, denoise and postprocess one micrograph (see preprocess.py).
    `sign` is the CTF sign array, or None to skip phase-flipping."""
    res = meta["max_resolution"]
    x, sigma, ft = preprocess(img, apix, res, sign=sign)
    x = denoise_tiled(model, x, **tiling)
    return postprocess(x, sigma, img.shape, apix, res, width=width,
                       sign=sign if flip_back else None, merge_ft=ft if merge else None)


def denoise_micrographs(df, model, meta, outdir, flip_back=False, merge=False, width=2.,
                        **tiling):
    """Denoise every micrograph in a STAR table into `outdir`.
    Returns a copy of the table that points at the denoised images."""
    check_ctf(df, meta)
    out = output_paths(df[Relion.MICROGRAPH_NAME], outdir)
    os.makedirs(outdir, exist_ok=True)
    for _, row in tqdm(df.iterrows(), desc="Denoising", total=len(df)):
        mic = row[Relion.MICROGRAPH_NAME]
        img, header_apix = read_mic(mic)
        apix = pixel_size(row, header_apix)
        sign = image.ctf_sign(img.shape, apix, row) if meta["phaseflip"] else None
        new = restore_image(model, meta, img, apix, sign=sign, flip_back=flip_back,
                            merge=merge, width=width, **tiling)
        write_mic(out[mic], new, apix)
    df = df.copy()
    df[Relion.MICROGRAPH_NAME] = df[Relion.MICROGRAPH_NAME].map(out)
    return df


def denoise_particles(df, model, meta, outdir, flip_back=False, width=2., batch_size=64,
                      chunk=1024):
    """Denoise the particles of a STAR table, one box at a time.

    Each particle is phase-flipped with its own CTF, Fourier-cropped to the
    model's pixel size, denoised and returned to its original box size.
    Stacks are read and written `chunk` particles at a time through memory
    maps, so memory use does not depend on the size of the data set.

    Each output stack holds only the particles the table refers to, in table
    order. Returns a copy of the table that points at the new stacks.
    """
    if UCSF.IMAGE_PATH not in df:
        raise ValueError("STAR file has no particle images (rlnImageName)")
    check_ctf(df, meta)
    out = output_paths(df[UCSF.IMAGE_PATH], outdir)
    os.makedirs(outdir, exist_ok=True)
    res = meta["max_resolution"]
    df = df.copy()
    pbar = tqdm(desc="Denoising", total=len(df), unit="ptcl")
    for path, group in df.groupby(UCSF.IMAGE_PATH, sort=False):
        with mrcfile.mmap(path, permissive=True) as src:
            stack = src.data if src.data.ndim == 3 else src.data[None]
            apix = pixel_size(group, float(src.voxel_size.x))
            shape = stack.shape[-2:]
            with mrcfile.new_mmap(out[path], shape=(len(group),) + shape,
                                  mrc_mode=2, overwrite=True) as dst:
                for i in range(0, len(group), chunk):
                    rows = group.iloc[i:i + chunk]
                    imgs = np.array(stack[rows[UCSF.IMAGE_INDEX].to_numpy()], dtype=np.float32)
                    sign = None
                    if meta["phaseflip"]:
                        sign = np.array([image.ctf_sign(shape, apix, r) for _, r in rows.iterrows()])
                    x, sigma, _ = preprocess(imgs, apix, res, sign=sign)
                    x = denoise_stack(model, x, batch_size)
                    dst.data[i:i + len(rows)] = postprocess(
                        x, sigma, shape, apix, res, width=width, sign=sign if flip_back else None)
                    pbar.update(len(rows))
                dst.voxel_size = apix
                dst.set_image_stack()
        df.loc[group.index, UCSF.IMAGE_INDEX] = np.arange(len(group))
    pbar.close()
    df[UCSF.IMAGE_PATH] = df[UCSF.IMAGE_PATH].map(out)
    return df
