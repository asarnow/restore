# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# The wide-activation U-net used by restore, and checkpoint handling.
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
import os
import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

LINEAR = 0.8  # Width of the linear bottleneck relative to the block width.


def conv_same(cin, cout, k):
    """k x k convolution that preserves image size. For even k the extra
    row and column of zero padding go on the bottom and right."""
    lo = (k - 1) // 2
    return nn.Sequential(nn.ZeroPad2d((lo, k - 1 - lo, lo, k - 1 - lo)), nn.Conv2d(cin, cout, k))


class WABlock(nn.Module):
    """Wide-activation residual block (Yu et al., WDSR): 1x1 expansion, ReLU,
    1x1 linear reduction, k x k convolution, added to the input."""

    def __init__(self, f, e, k):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(f, f * e, 1),
            nn.ReLU(),
            nn.Conv2d(f * e, int(f * LINEAR), 1),
            conv_same(int(f * LINEAR), f, k))

    def forward(self, x):
        return x + self.body(x)


def upsample(f, e, k):
    """Widen to 4f, apply a wide-activation block, then depth-to-space."""
    return nn.Sequential(nn.Conv2d(f, f * 4, 1), nn.ReLU(), WABlock(f * 4, e, k), nn.PixelShuffle(2))


class WAUNet(nn.Module):
    """Wide-activation U-net of Palovcak et al. (2021), Figure S1.

    Each encoder level is a stack of wide-activation blocks ending in a
    stride-2 convolution, summed with the max-pooled input. Each decoder
    level merges the skip connection, applies wide-activation blocks and
    upsamples by depth-to-space, summed with the directly upsampled input.
    The decoder uses even kernels to avoid checkerboard artefacts
    (Odena et al.).

    Input and output are (b, 1, ny, nx), with ny and nx divisible by
    2**layers (`self.stride`).
    """

    def __init__(self, layers=3, blocks=4, filters=32, expansion=4, kernel=3, decoder_kernel=4):
        super().__init__()
        f, e, k, dk = filters, expansion, kernel, decoder_kernel
        self.hparams = dict(layers=layers, blocks=blocks, filters=f, expansion=e,
                            kernel=k, decoder_kernel=dk)
        self.stride = 2 ** layers
        self.head = conv_same(1, f, k)
        self.pool = nn.MaxPool2d(2)
        self.down = nn.ModuleList(
            nn.Sequential(*[WABlock(f, e, k) for _ in range(blocks)],
                          nn.Conv2d(f, f, 3, stride=2, padding=1), nn.ReLU())
            for _ in range(layers))
        self.shortcut = nn.ModuleList(upsample(f, e, dk) for _ in range(layers))
        self.merge = nn.ModuleList(
            nn.Sequential(nn.Conv2d(2 * f, f, 1), nn.ReLU()) for _ in range(layers))
        self.up = nn.ModuleList(
            nn.Sequential(*[WABlock(f, e, dk) for _ in range(blocks - 1)], upsample(f, e, dk))
            for _ in range(layers))
        self.tail = nn.Sequential(nn.Conv2d(f, f, 1), nn.ReLU(), nn.Conv2d(f, 1, 1))

    def forward(self, x):
        n = self.head(x)
        skips = []
        for down in self.down:
            n = down(n) + self.pool(n)
            skips.append(n)
        # As in the original, the lowest level concatenates n with itself.
        for shortcut, merge, up, skip in zip(self.shortcut, self.merge, self.up, reversed(skips)):
            n = up(merge(torch.cat((n, skip), dim=1))) + shortcut(n)
        return self.tail(n)


def get_device(name="auto"):
    """Resolve a device name. 'auto' prefers CUDA, then Metal (MPS), then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def add_weight_norm(model):
    """Reparameterize every convolution as direction and magnitude
    (Salimans & Kingma). The function computed by the model is unchanged."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and not parametrize.is_parametrized(m, "weight"):
            weight_norm(m)
    return model


def plain_state_dict(model):
    """State dict with any weight normalization folded back into the weights,
    so checkpoints do not depend on how the model was trained."""
    state = {k: v.cpu() for k, v in model.state_dict().items() if "parametrizations" not in k}
    for name, m in model.named_modules():
        if parametrize.is_parametrized(m, "weight"):
            state[f"{name}.weight"] = m.weight.detach().cpu()  # Direction times magnitude.
    return state


def save_model(path, model, train=None, **meta):
    """Write weights with the architecture arguments and the preprocessing
    settings (`meta`) the model was trained with. `train` is the state
    needed to resume training, if any. The file is replaced atomically, so
    an interrupted run leaves the previous checkpoint intact."""
    tmp = f"{path}.tmp"
    ckpt = dict(state_dict=plain_state_dict(model), hparams=model.hparams, meta=meta)
    if train:
        ckpt["train"] = train
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    """The contents of a model file, on the CPU. Files of version 0.2.0
    recorded phase-flipping as a flag and are brought up to date."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    if "phaseflip" in meta:
        meta.update(ctf="flip" if meta.pop("phaseflip") else "none", norm="patch", window=192, ssnr=None)
    return ckpt


def load_model(path, device="cpu"):
    """Returns the model on `device` and the metadata saved with it."""
    ckpt = load_checkpoint(path)
    model = WAUNet(**ckpt["hparams"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt["meta"]
