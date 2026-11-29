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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from pyem import star
from pyem.star import Relion
from restore import image
from restore.denoise import check_ctf, pixel_size, prefetch, read_mic
from restore.model import WAUNet, add_weight_norm, load_checkpoint, load_model, save_model
from restore.preprocess import preprocess

log = logging.getLogger(__name__)

WINDOW = 192  # Training patch size in binned pixels.
NORMS = ("patch", "global", "local")
LOSSES = ("l2", "l1", "ctf")
SETTINGS = ("max_resolution", "ctf", "norm", "window")  # Recorded with patches and models.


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


def read_pair(paths):
    """The two half-sums of a micrograph as a (2, ny, nx) array, and the
    header pixel size."""
    (even, apix), (odd, _) = (read_mic(p) for p in paths)
    return np.stack((even, odd)), apix


def binned(x, apix, max_resolution):
    """Fourier-crop (n, ny, nx) images to the model's pixel size, without
    filtering. Returns the images and their pixel size."""
    shape = image.binned_shape(x.shape[-2:], apix, max_resolution)
    ft = image.fourier_crop(image.rfft2(x), x.shape[-2:], shape)
    return image.irfft2(ft, shape), apix * x.shape[-2] / shape[0]


def estimate_ssnr(df, pairs, max_resolution, window=WINDOW, device="cpu", n=20):
    """Spectral signal-to-noise ratio of the object in one half-sum, from up
    to `n` micrographs spread over the table.

    In each Fourier ring the signal power is the cross power of the two
    halves and the noise power is the rest. The signal power is CTF^2 times
    that of the object, so dividing by the mean CTF^2 of the ring gives the
    SSNR an image would have with a CTF of 1, which is what a Wiener filter
    needs. Returns (step, values): the SSNR at frequencies 0, step, ... 1/Å.
    """
    rings = window // 2 + 1
    ring = image.ring_index(window, device)
    taper = torch.hann_window(window, periodic=False, device=device)
    taper = torch.outer(taper, taper)  # Keeps strong low frequencies from leaking into CTF zeros.
    # A tapered patch has its power spectrum convolved with that of the taper.
    # CTF^2 gets the same blur, as a product with the taper's autocorrelation.
    autocorr = image.irfft2(image.rfft2(taper).abs() ** 2, taper.shape) / (taper ** 2).sum()
    signal, noise, ctf2 = (torch.zeros(rings, device=device) for _ in range(3))
    rows = np.unique(np.linspace(0, len(df) - 1, min(n, len(df))).round().astype(int))
    for i in tqdm(rows, desc="Estimating SSNR"):
        x, header_apix = read_pair(pairs[i])
        row = df.iloc[i]
        x, apix = binned(torch.from_numpy(x).to(device), pixel_size(row, header_apix), max_resolution)
        even, odd = (image.rfft2(image.patches(h, window) * taper) for h in x)
        cross = (even * odd.conj()).real.mean(dim=0)
        total = (even.abs() ** 2 + odd.abs() ** 2).mean(dim=0) / 2
        s, a = image.freq_grid((window, window), apix, device)
        signal += image.ring_mean(cross, ring, rings)
        noise += image.ring_mean(total - cross, ring, rings)
        c2 = image.irfft2(image.ctf(s, a, image.ctf_params(row)) ** 2, taper.shape)
        ctf2 += image.ring_mean(image.rfft2(c2 * autocorr).real, ring, rings)
    signal, noise, ctf2 = (v.cpu().numpy() / len(rows) for v in (signal, noise, ctf2))
    ok = ctf2 > 0.05  # Elsewhere the ratio is unreliable; interpolate over those rings.
    ssnr = np.interp(np.arange(rings), np.flatnonzero(ok), (signal / ctf2 / noise)[ok])
    ssnr = np.convolve(np.pad(ssnr.clip(1e-3), 1, mode="edge"), np.ones(3) / 3, mode="valid")
    return 1. / (window * apix), ssnr.tolist()


def holdout(n, fraction, seed=0):
    """Boolean mask of the round(fraction * n) items held out for validation."""
    mask = np.zeros(n, dtype=bool)
    mask[np.random.default_rng(seed).choice(n, int(round(fraction * n)), replace=False)] = True
    return mask


def prepare(df, out, halves, max_resolution, ctf="flip", norm="patch", validation=0.1, seed=0,
            window=WINDOW, device="cpu"):
    """Write even/odd training patches to an HDF5 file.

    Each half-sum goes through preprocess() and is cut into window x window
    patches. `norm` sets how intensities are scaled:
      'patch'   each patch is z-scored (the paper's training scheme);
      'global'  the micrograph is z-scored, as it is when denoising;
      'local'   the micrograph is z-scored over a sliding window, here and
                when denoising.
    A fraction `validation` of the micrographs is held out: their patches go
    to a separate group, and a STAR file listing them is written beside `out`.

    The file records the settings used and, with CTF correction, the SSNR
    curve of the data, so that training and denoising can repeat them
    without being told. Returns the numbers of training and validation
    patch pairs written.
    """
    meta = dict(max_resolution=float(max_resolution), ctf=ctf, norm=norm, window=int(window))
    check_ctf(df, meta)
    pairs = half_paths(df, halves)
    ssnr = estimate_ssnr(df, pairs, max_resolution, window, device) if ctf != "none" else None
    held = holdout(len(df), validation, seed)
    with h5py.File(out, "w") as f:
        f.attrs.update(meta)
        if ssnr:
            f.attrs["ssnr_step"] = ssnr[0]
            f["ssnr"] = np.array(ssnr[1])
        for name in ("train", "val"):
            f.create_dataset(f"{name}/pairs", (0, 2, window, window), maxshape=(None, 2, window, window),
                             chunks=(1, 2, window, window), dtype="float16")
            f.create_dataset(f"{name}/ctf", (0, len(image.CTF_FIELDS)), maxshape=(None, len(image.CTF_FIELDS)),
                             dtype="float32")
        rows = tqdm(zip(df.iterrows(), prefetch(read_pair, pairs), held), desc="Preparing", total=len(df))
        for (_, row), (x, header_apix), val in rows:
            apix = pixel_size(row, header_apix)
            p = image.ctf_params(row) if ctf != "none" else np.zeros(len(image.CTF_FIELDS), dtype=np.float32)
            corr = image.ctf_filter(x.shape[-2:], apix, p, ctf, ssnr, device) if ctf != "none" else None
            ny = x.shape[-2]
            x, _, _ = preprocess(torch.from_numpy(x).to(device), apix, max_resolution, corr=corr,
                                 window=window if norm == "local" else 0)
            f.attrs["apix"] = apix * ny / x.shape[-2]  # Pixel size of the patches.
            if min(x.shape[-2:]) < window:
                raise ValueError(f"{row[Relion.MICROGRAPH_NAME]} is smaller than one {window}-pixel "
                                 "patch after binning")
            patches = torch.stack([image.patches(h, window) for h in x], dim=1)
            if norm == "patch":
                patches = image.normalize(patches)[0]
            group = f["val" if val else "train"]
            for dset, new in ((group["pairs"], patches.cpu().numpy()), (group["ctf"], p[None].repeat(len(patches), 0))):
                dset.resize(len(dset) + len(new), axis=0)
                dset[-len(new):] = new
        n = len(f["train/pairs"]), len(f["val/pairs"])
    if held.any():
        star.write_star(os.path.splitext(out)[0] + "_val.star", df[held].copy())
    log.info("Wrote %d training and %d validation patch pairs from %d micrographs to %s", *n, len(df), out)
    return n


def read_settings(f):
    """Preprocessing settings recorded in a patch file by prepare()."""
    meta = {k: f.attrs[k].item() if hasattr(f.attrs[k], "item") else f.attrs[k] for k in SETTINGS}
    meta["ssnr"] = (float(f.attrs["ssnr_step"]), f["ssnr"][:].tolist()) if "ssnr" in f else None
    return meta


class BatchReader(Dataset):
    """Reads batches of patch pairs from disk, for data sets too large for
    memory. Indexed with an array of patch numbers."""

    def __init__(self, path):
        self.path = path
        self.file = None  # Opened lazily: h5py handles cannot cross processes.

    def __getitem__(self, idx):
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        rows, inverse = np.unique(np.asarray(idx), return_inverse=True)  # h5py wants sorted, unique rows.
        group = self.file["train"]
        return torch.from_numpy(group["pairs"][rows][inverse]), torch.from_numpy(group["ctf"][rows][inverse])


def batches(source, idx, device, workers=2):
    """Yield float32 patch pairs (b, 2, w, w) and their CTF parameters (b, 7)
    on `device` for each row of patch numbers in `idx`. `source` is a
    BatchReader or a (pairs, ctf) tuple of tensors held in memory."""
    if isinstance(source, BatchReader):
        loader = DataLoader(source, sampler=idx.tolist(), batch_size=None, num_workers=workers,
                            pin_memory=device.type == "cuda")
        for pairs, p in loader:
            yield pairs.to(device, torch.float32), p.to(device)
    else:
        pairs, p = source
        for row in idx.to(pairs.device):
            yield pairs[row].to(device, torch.float32), p[row].to(device)


def augmented(pairs, g):
    """Give each patch pair a random rotation and reflection, the same for
    both halves, and swap its halves at random. The noise2noise objective is
    symmetric in the two halves, so every pair serves both ways."""
    k = torch.randint(8, (len(pairs),), generator=g)
    swap = torch.randint(2, (len(pairs),), generator=g)
    out = torch.empty_like(pairs)
    for j in k.unique().tolist():
        # Indices are found on the CPU: a boolean mask on the GPU would
        # make every step wait for the device.
        m = (k == j).nonzero()[:, 0].to(pairs.device)
        out[m] = image.dihedral(pairs[m], j)
    m = swap.nonzero()[:, 0].to(pairs.device)
    out[m] = out[m].flip(1)
    return out


def ctf_weights(p, window, apix):
    """Weights (b, window, window//2+1) for a Fourier-space squared error
    that follows the signal: CTF^2, which is zero where the target holds only
    noise. Astigmatism is ignored so that the weights are the same for every
    rotation and reflection of a patch.

    The weights include the multiplicity of the half-transform and average
    1, so that with a CTF of 1 the weighted error equals the mean squared
    error in real space.
    """
    p = p.clone()
    p[:, :2] = p[:, :2].mean(dim=1, keepdim=True)
    s, a = image.freq_grid((window, window), apix, p.device)
    h = torch.full((window // 2 + 1,), 2., device=p.device)
    h[0] = h[-1] = 1.  # Columns that are their own Hermitian mates.
    w = image.ctf(s, a, p) ** 2 * h
    return w * (window ** 2 / w.sum(dim=(-2, -1), keepdim=True))


def error(d, y, loss="l2", w=None):
    """Mean error between network output d and target y, (b, 1, w, w).
    'ctf' is the squared error weighted in Fourier space by ctf_weights."""
    if loss == "l1":
        return (d - y).abs().mean()
    if loss == "l2":
        return ((d - y) ** 2).mean()
    r = torch.fft.rfft2((d - y).float()[:, 0], norm="ortho")
    return (w * r.abs() ** 2).mean(dim=0).sum() / (d.shape[-2] * d.shape[-1])


def validation_loss(model, pairs, device, amp=False, batch_size=32):
    """Mean squared error between the denoised even patches and the odd."""
    total = 0.
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, enabled=amp):
        for i in range(0, len(pairs), batch_size):
            x = pairs[i:i + batch_size].to(device, torch.float32)
            total += ((model(x[:, :1]).float() - x[:, 1:]) ** 2).sum().item()
    return total / pairs[:, 0].numel()


def learning_rate_factor(epoch, epochs):
    """Halve the learning rate after each quarter of training."""
    return 0.5 ** min(3, 4 * epoch // epochs)


def train(data, out, init=None, resume=False, epochs=100, steps=500, batch_size=10, lr=1e-4,
          loss="l2", noise_weight=1., augment=True, amp=True, device="cpu", load="gpu",
          workers=2, seed=0):
    """Train a denoising network on patch pairs and save it to `out`.

    One network input is the even (or odd) patch and the target is the other
    (noise2noise, Lehtinen et al.). An epoch is `steps` batches drawn at
    random. `loss` is the error between output and target (see error()).

    `noise_weight` trades residual noise against bias. With D1 and D2 the
    denoised halves, mean((D1 - D2)^2) / 2 estimates the noise left in the
    output, and the noise2noise error is that noise plus the bias (plus a
    constant). Adding (noise_weight - 1) times the noise estimate therefore
    minimizes bias + noise_weight * noise: below 1 the output is noisier
    and less biased, above 1 smoother. It costs a second forward pass.

    `load` says where the patches live during training: 'gpu' (the training
    device; fastest), 'ram', or 'disk' for data sets that fit in neither.

    The checkpoint is rewritten after every epoch with the optimizer state,
    so that `resume` continues an interrupted run exactly. Returns the
    history: the mean training loss and validation loss of each epoch.
    """
    device = torch.device(device)
    amp = amp and device.type == "cuda"
    with h5py.File(data, "r") as f:
        meta, apix = read_settings(f), float(f.attrs["apix"])
        n = len(f["train/pairs"])
        store = "cpu" if load == "ram" else device
        source = BatchReader(data) if load == "disk" else tuple(
            torch.from_numpy(f[f"train/{k}"][:]).to(store) for k in ("pairs", "ctf"))
        val = torch.from_numpy(f["val/pairs"][:]) if len(f["val/pairs"]) else None
    if loss == "ctf" and meta["ctf"] == "none":
        raise ValueError("The CTF-weighted loss needs data prepared with CTF correction")

    torch.manual_seed(seed)
    state = load_checkpoint(out).get("train") if resume else None
    if resume and state is None:
        raise ValueError(f"{out} holds no training state to resume from")
    if init:
        model, init_meta = load_model(init)
        if any(init_meta[k] != meta[k] for k in SETTINGS):
            log.warning("Initial model and training data were prepared with different settings")
    else:
        model = WAUNet()
    model = add_weight_norm(model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8)
    scaler = torch.amp.GradScaler(enabled=amp)
    history = dict(loss=[], val=[])
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    start = len(history["loss"])
    log.info("Training on %d patch pairs on %s, from epoch %d", n, device, start + 1)

    for epoch in range(start, epochs):
        t0 = time.time()
        for group in opt.param_groups:
            group["lr"] = lr * learning_rate_factor(epoch, epochs)
        g = torch.Generator().manual_seed(seed * 100003 + epoch)  # Same batches on resume.
        idx = torch.randint(n, (steps, batch_size), generator=g)
        total = torch.zeros((), device=device)
        model.train()
        for pairs, p in tqdm(batches(source, idx, device, workers), total=steps,
                             desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            pairs = augmented(pairs, g) if augment else pairs
            x, y = pairs[:, :1], pairs[:, 1:]
            w = ctf_weights(p, x.shape[-1], apix) if loss == "ctf" else None
            with torch.autocast(device.type, enabled=amp):
                d = model(x)
                err = error(d, y, loss, w)
                if noise_weight != 1:
                    d2 = model(y)
                    err = (err + error(d2, x, loss, w)) / 2
                    err = err + (noise_weight - 1) * ((d.float() - d2.float()) ** 2).mean() / 2
            opt.zero_grad(set_to_none=True)
            scaler.scale(err).backward()
            scaler.step(opt)
            scaler.update()
            total += err.detach()
        history["loss"].append(total.item() / steps)
        history["val"].append(validation_loss(model, val, device, amp) if val is not None else float("nan"))
        save_model(out, model, train=dict(model=model.state_dict(), opt=opt.state_dict(),
                                          scaler=scaler.state_dict(), history=history), **meta)
        log.info("Epoch %d/%d: loss %.4f, validation %.4f, lr %.2g, %.0f s", epoch + 1, epochs,
                 history["loss"][-1], history["val"][-1], opt.param_groups[0]["lr"], time.time() - t0)
    return history
