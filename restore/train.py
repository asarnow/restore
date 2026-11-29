# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# Training data preparation and noise2noise training.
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
import time
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler
from tqdm import tqdm
from pyem.star import Relion
from restore import image
from restore.denoise import check_ctf, pixel_size, read_mic
from restore.model import WAUNet, add_weight_norm, load_model, save_model
from restore.preprocess import preprocess

log = logging.getLogger(__name__)

WINDOW = 192  # Training patch size in binned pixels.


def half_paths(df, halves):
    """Paths of the even and odd half-sums of every micrograph in a table.

    `halves` is (full, even, odd): the tag in the micrograph file name and
    the tags that replace it, e.g. ("DW", "EVN", "ODD") for MotionCor2
    -SplitSum output. Only the file name is changed, never the directory.
    Raises if a tag or a file is missing, before any processing starts.
    """
    full, even, odd = halves
    pairs, missing = [], []
    for mic in df[Relion.MICROGRAPH_NAME]:
        d, name = os.path.split(mic)
        if full not in name:
            raise ValueError(f"'{full}' does not occur in micrograph name {name}")
        pair = tuple(os.path.join(d, tag.join(name.rsplit(full, 1))) for tag in (even, odd))
        missing += [p for p in pair if not os.path.exists(p)]
        pairs.append(pair)
    if missing:
        raise FileNotFoundError(f"{len(missing)} half-sum images not found, e.g. {missing[0]}")
    return pairs


def prepare(df, out, halves, max_resolution, phaseflip=True, window=WINDOW):
    """Write normalized even/odd training patches to an HDF5 file.

    Each half-sum goes through preprocess() and is cut into window x window
    patches, each z-scored. The file records the settings used, so that
    training and denoising can repeat them without being told.
    Returns the number of patch pairs written.
    """
    meta = dict(max_resolution=float(max_resolution), phaseflip=bool(phaseflip))
    check_ctf(df, meta)
    pairs = half_paths(df, halves)
    with h5py.File(out, "w") as f:
        dsets = [f.create_dataset(name, (0, window, window), maxshape=(None, window, window),
                                  chunks=(1, window, window), dtype="float32")
                 for name in ("even", "odd")]
        f.attrs.update(meta, window=window)
        rows = tqdm(zip(df.iterrows(), pairs), desc="Preparing", total=len(df))
        for (_, row), pair in rows:
            for dset, path in zip(dsets, pair):
                img, header_apix = read_mic(path)
                apix = pixel_size(row, header_apix)
                sign = image.ctf_sign(img.shape, apix, row) if phaseflip else None
                x, _, _ = preprocess(img, apix, max_resolution, sign=sign)
                if min(x.shape) < window:
                    raise ValueError(f"{path} is smaller than one {window}-pixel patch after binning")
                p, _ = image.normalize(image.patches(x, window))
                dset.resize(len(dset) + len(p), axis=0)
                dset[-len(p):] = p
        n = len(dsets[0])
    log.info("Wrote %d patch pairs from %d micrographs to %s", n, len(df), out)
    return n


class PatchDataset(Dataset):
    """Even/odd patch pairs from a file written by prepare().

    With augment, both patches get the same random rotation and flip, and
    which half is the input is chosen at random. The noise2noise objective
    is symmetric in the two halves, so every pair serves both ways.
    """

    def __init__(self, path, augment=True):
        self.path, self.augment = path, augment
        self.file = None  # Opened lazily: h5py handles cannot cross processes.
        with h5py.File(path, "r") as f:
            self.n = len(f["even"])
            self.meta = dict(max_resolution=float(f.attrs["max_resolution"]),
                             phaseflip=bool(f.attrs["phaseflip"]))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        pair = torch.from_numpy(np.stack((self.file["even"][i], self.file["odd"][i])))
        if self.augment:
            k, flip, swap = (int(torch.randint(n, ())) for n in (4, 2, 2))
            pair = torch.rot90(pair, k, dims=(1, 2))
            pair = pair.flip(2) if flip else pair
            pair = pair.flip(0) if swap else pair
        return pair[:1], pair[1:]


def learning_rate_factor(epoch, epochs):
    """Halve the learning rate after each quarter of training."""
    return 0.5 ** min(3, 4 * epoch // epochs)


def train(data, out, init=None, epochs=100, steps=500, batch_size=10, lr=1e-4,
          augment=True, amp=False, device="cpu", workers=2):
    """Train a denoising network on patch pairs and save it to `out`.

    One network input is the even (or odd) patch and the target is the other
    (noise2noise, Lehtinen et al.), with mean squared error. An epoch is
    `steps` batches drawn at random. The checkpoint is rewritten after every
    epoch. Returns the mean loss of each epoch.
    """
    device = torch.device(device)
    dataset = PatchDataset(data, augment=augment)
    meta = dataset.meta
    if init:
        model, init_meta = load_model(init)
        if init_meta != meta:
            log.warning("Initial model was trained with %s but the data were prepared with %s",
                        init_meta, meta)
    else:
        model = WAUNet()
    model = add_weight_norm(model).to(device)
    if amp and device.type != "cuda":
        log.warning("Mixed precision is only used on CUDA; ignoring --amp")
        amp = False

    sampler = RandomSampler(dataset, replacement=True, num_samples=steps * batch_size)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
                        persistent_workers=workers > 0, pin_memory=device.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: learning_rate_factor(e, epochs))
    scaler = torch.amp.GradScaler(enabled=amp)
    log.info("Training on %d patch pairs on %s", len(dataset), device)

    losses = []
    for epoch in range(epochs):
        t0 = time.time()
        total = 0.
        model.train()
        for x, y in tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, enabled=amp):
                loss = torch.nn.functional.mse_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
        sched.step()
        losses.append(total / len(loader))
        save_model(out, model, **meta)
        log.info("Epoch %d/%d: loss %.4f, lr %.2g, %.0f s", epoch + 1, epochs, losses[-1],
                 lr * learning_rate_factor(epoch, epochs), time.time() - t0)
    return losses
