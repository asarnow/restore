import numpy as np
import pytest
import torch
from torch import nn
from restore import image, model as M
from restore.denoise import denoise_batch, denoise_tiled


class Identity(nn.Module):
    stride = 8

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x


class Blur(Identity):
    """3x3 convolution: receptive field radius 1."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def test_size_matches_paper():
    """The paper reports 96 convolutional layers and 2.3 million parameters."""
    net = M.WAUNet()
    assert sum(isinstance(m, nn.Conv2d) for m in net.modules()) == 96
    assert sum(p.numel() for p in net.parameters()) == 2383826


@pytest.mark.parametrize("shape", [(64, 64), (48, 80)])
def test_forward_shape(shape):
    net = M.WAUNet()
    assert net(torch.zeros(2, 1, *shape)).shape == (2, 1, *shape)


def randn(*shape):
    return torch.from_numpy(np.random.default_rng(0).standard_normal(shape).astype(np.float32))


def test_denoise_batch_pads_any_size():
    x = randn(3, 37, 50)
    assert torch.equal(denoise_batch(Identity(), x), x)
    assert denoise_batch(M.WAUNet(), x).shape == x.shape


def test_tta():
    """Averaging over the 8 transforms leaves an identity alone and makes
    any network commute with them."""
    x = randn(2, 40, 48)
    assert torch.allclose(denoise_batch(Identity(), x, tta=True), x, atol=1e-6)
    torch.manual_seed(0)
    net = M.WAUNet(layers=2, blocks=1, filters=8)
    x = randn(1, 48, 48)
    out = denoise_batch(net, x, tta=True)
    for k in (1, 6):
        assert torch.allclose(denoise_batch(net, image.dihedral(x, k), tta=True), image.dihedral(out, k), atol=1e-5)
    assert not torch.allclose(denoise_batch(net, image.dihedral(x, 1)), image.dihedral(denoise_batch(net, x), 1),
                              atol=1e-5)


def test_tiled_identity():
    img = randn(150, 201)
    out = denoise_tiled(Identity(), img, tile=64, overlap=16, batch_size=5)
    assert torch.allclose(out, img, atol=1e-6)


def test_tiled_matches_whole_for_small_receptive_field():
    # Sizes divisible by the stride, so neither path pads the image border.
    img = randn(152, 200)
    net = Blur()
    whole = denoise_tiled(net, img, tile=0)
    tiled = denoise_tiled(net, img, tile=64, overlap=16)
    assert torch.allclose(tiled, whole, atol=1e-5)


def test_weight_norm_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    net = M.WAUNet(layers=2, blocks=2, filters=8)
    x = torch.randn(1, 1, 32, 32)
    y = net(x)
    M.add_weight_norm(net)
    assert torch.allclose(net(x), y, atol=1e-5)  # Reparameterization only.
    path = tmp_path / "model.pt"
    meta = dict(max_resolution=4.5, ctf="wiener", norm="local", window=192, ssnr=(0.002, [3., 2., 1.]))
    M.save_model(path, net, **meta)
    net2, meta2 = M.load_model(path)
    assert meta2 == meta
    assert net2.hparams["filters"] == 8
    assert all("parametrizations" not in k for k in net2.state_dict())
    assert torch.allclose(net2(x), y, atol=1e-5)


def test_old_checkpoint_is_upgraded(tmp_path):
    M.save_model(tmp_path / "m.pt", M.WAUNet(layers=1, blocks=1, filters=4), max_resolution=4.5, phaseflip=True)
    _, meta = M.load_model(tmp_path / "m.pt")
    assert meta == dict(max_resolution=4.5, ctf="flip", norm="patch", window=192, ssnr=None)


def test_gpu_matches_cpu():
    device = M.get_device()
    if device.type == "cpu":
        pytest.skip("no CUDA or MPS device")
    torch.manual_seed(0)
    net = M.WAUNet()
    x = randn(2, 64, 72)
    cpu = denoise_batch(net, x)
    gpu = denoise_batch(net.to(device), x.to(device)).cpu()
    # cuDNN uses TF32 on recent NVIDIA cards, good to about 1e-3.
    assert torch.allclose(cpu, gpu, atol=5e-3)
    if device.type == "cuda":  # Half precision.
        assert torch.allclose(cpu, denoise_batch(net, x.to(device), amp=True).cpu(), atol=5e-2)
