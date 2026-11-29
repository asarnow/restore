"""End-to-end tests on synthetic data: every subcommand, through the CLI."""
import os
import h5py
import mrcfile
import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from pyem import star
from pyem.star import Relion
from restore import image, snr
from restore import train as T
from restore.cli import main
from restore.model import WAUNet, load_model, save_model
from restore.train import learning_rate_factor

APIX, RES, N, BOX = 1.5, 6.0, 512, 96
MIC_STAR = """
data_
loop_
_rlnMicrographName
_rlnMicrographPixelSize
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnVoltage
_rlnSphericalAberration
_rlnAmplitudeContrast
"""
PTCL_STAR = MIC_STAR.replace("_rlnMicrographName", "_rlnImageName").replace(
    "_rlnMicrographPixelSize", "_rlnImagePixelSize")
CTF = f"{APIX} 12000 11500 20 300 2.7 0.07"


def write(path, data):
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data.astype(np.float32))
        mrc.voxel_size = APIX


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Four micrographs with shared signal and independent noise in the
    even and odd halves, and two particle stacks cut from the first."""
    d = tmp_path_factory.mktemp("data")
    cwd = os.getcwd()
    os.chdir(d)  # STAR paths are relative to the working directory.
    rng = np.random.default_rng(0)
    os.mkdir("mics")
    signals = []
    with open("mics.star", "w") as f:
        f.write(MIC_STAR)
        for i in range(4):
            s = gaussian_filter(rng.standard_normal((N, N)), 4)
            s /= s.std()
            even, odd = (s + 2 * rng.standard_normal((N, N)) for _ in range(2))
            write(f"mics/m{i}_DW.mrc", even + odd)
            write(f"mics/m{i}_EVN.mrc", even)
            write(f"mics/m{i}_ODD.mrc", odd)
            signals.append(s)
            f.write(f"mics/m{i}_DW.mrc {CTF}\n")
    full = mrcfile.read("mics/m0_DW.mrc")
    boxes = np.array([full[y:y + BOX, x:x + BOX] for y in (0, 200) for x in (0, 100, 200, 300)])
    write("a.mrcs", boxes)
    write("b.mrcs", boxes[::-1])
    with open("ptcls.star", "w") as f:  # A subset, out of order, across two stacks.
        f.write(PTCL_STAR)
        for name in ("000004@a.mrcs", "000001@a.mrcs", "000008@b.mrcs", "000006@a.mrcs"):
            f.write(f"{name} {CTF}\n")
    yield dict(dir=d, signals=signals, boxes=boxes)
    os.chdir(cwd)


TRAIN = ["--steps", "40", "--batch-size", "4", "--lr", "5e-4"]
QUICK = ["--epochs", "1", "--steps", "2", "--batch-size", "2"]


@pytest.fixture(scope="module")
def trained(data):
    assert main(["prepare", "mics.star", "-o", "patches.h5", "-r", str(RES), "--validation", "0.25"]) == 0
    assert main(["train", "patches.h5", "-o", "model.pt", "--epochs", "4"] + TRAIN) == 0
    return "model.pt"


def test_prepare(trained):
    with h5py.File("patches.h5") as f:
        pairs = f["train/pairs"][:].astype(np.float32)
        assert pairs.shape == (3 * 4, 2, 192, 192) and f["train/pairs"].dtype == np.float16  # 256 px binned -> 2x2.
        assert f["val/pairs"].shape == (4, 2, 192, 192) and f["train/ctf"].shape == (12, 7)
        assert f.attrs["max_resolution"] == RES and f.attrs["ctf"] == "flip" and f.attrs["norm"] == "patch"
        assert np.isclose(f.attrs["apix"], 3.0) and len(f["ssnr"]) == 97
        assert np.allclose(pairs.std(axis=(2, 3)), 1, atol=1e-3)
        # Halves share signal: patches correlate, but are not identical.
        cc = np.corrcoef(pairs[0, 0].ravel(), pairs[0, 1].ravel())[0, 1]
        assert 0.05 < cc < 0.9
    held = star.parse_star("patches_val.star")
    assert len(held) == 1 and held[Relion.MICROGRAPH_NAME][0] in star.parse_star("mics.star")[Relion.MICROGRAPH_NAME].values


def test_holdout():
    mask = T.holdout(81, 0.1)
    assert mask.sum() == 8 and np.array_equal(mask, T.holdout(81, 0.1)) and not T.holdout(3, 0.1).any()


def test_missing_halves_fail_early(data, caplog):
    assert main(["prepare", "mics.star", "-o", "bad.h5", "--halves", "DW,EVEN,ODD"]) == 1
    assert "not found" in caplog.text and not os.path.exists("bad.h5")


def test_schedule():
    assert [learning_rate_factor(e, 100) for e in (0, 24, 25, 50, 75, 99)] == [1, 1, .5, .25, .125, .125]


def test_validation_is_reported(trained):
    history = torch.load(trained, weights_only=True)["train"]["history"]
    assert len(history["loss"]) == len(history["val"]) == 4
    assert history["val"][-1] < history["val"][0]


def test_resume_is_exact(trained, monkeypatch):
    """A run interrupted after two of four epochs and resumed gives the
    weights of an uninterrupted one."""
    args = ["train", "patches.h5", "--device", "cpu", "--steps", "3", "--batch-size", "2", "--epochs", "4"]
    assert main(args + ["-o", "straight.pt"]) == 0
    saves = []

    def interrupted(*a, **kw):
        save_model(*a, **kw)
        saves.append(1)
        if len(saves) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(T, "save_model", interrupted)
    with pytest.raises(KeyboardInterrupt):
        main(args + ["-o", "resumed.pt"])
    assert main(args + ["-o", "resumed.pt", "--resume"]) == 0
    a, b = (torch.load(f, weights_only=True) for f in ("straight.pt", "resumed.pt"))
    assert len(saves) == 4
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert a["train"]["history"] == b["train"]["history"]
    assert main(["train", "patches.h5", "-o", "none.pt", "--resume"]) == 1


def test_loss_functions():
    d, y = (torch.from_numpy(np.random.default_rng(i).standard_normal((3, 1, 32, 32))).float() for i in (0, 1))
    h = torch.full((17,), 2.)
    h[0] = h[-1] = 1
    assert torch.isclose(T.error(d, y, "ctf", h.expand(3, 32, 17)), T.error(d, y, "l2"), rtol=1e-5)
    p = torch.from_numpy(np.array([[12000, 11500, 20, 0, 300, 0.07, 2.7]] * 3, dtype=np.float32))
    w = T.ctf_weights(p, 32, 3.0)
    assert w.shape == (3, 32, 17) and torch.allclose(w.sum(dim=(1, 2)), torch.full((3,), 32. ** 2))
    assert T.error(d, y, "l1") < T.error(d, y, "l2")


def test_augment_keeps_pairs_together():
    pairs = torch.arange(6 * 2 * 4 * 4.).reshape(6, 2, 4, 4)
    out = T.augmented(pairs, torch.Generator().manual_seed(1))
    for a, b in zip(out, pairs):
        assert any(any(torch.equal(a, image.dihedral(c, k)) for k in range(8)) for c in (b, b.flip(0)))
    assert not torch.equal(out, pairs)


@pytest.mark.parametrize("load", ["ram", "disk"])
def test_patch_sources_agree(trained, load):
    idx = torch.tensor([[5, 0, 5], [11, 2, 3]])
    with h5py.File("patches.h5") as f:
        ref = torch.from_numpy(f["train/pairs"][:])
    source = T.BatchReader("patches.h5") if load == "disk" else (ref, torch.zeros(12, 7))
    got = [pairs for pairs, _ in T.batches(source, idx, torch.device("cpu"), workers=0)]
    assert all(torch.equal(g, ref[row].float()) for g, row in zip(got, idx))


@pytest.mark.parametrize("options", [["--loss", "l1"], ["--loss", "ctf", "--noise-weight", "0.5"],
                                     ["--load", "disk", "--workers", "0"], ["--load", "ram", "--no-augment"]])
def test_training_options(trained, options):
    assert main(["train", "patches.h5", "-o", "option.pt"] + QUICK + options) == 0


@pytest.mark.parametrize("prep", [["--norm", "global"], ["--norm", "local"], ["--ctf", "wiener"], ["--ctf", "none"]])
def test_preparation_options(data, prep):
    """Every way of preparing data trains and denoises with matching settings."""
    assert main(["prepare", "mics.star", "-o", "option.h5", "-r", str(RES)] + prep) == 0
    assert main(["train", "option.h5", "-o", "option.pt"] + QUICK) == 0
    _, meta = load_model("option.pt")
    assert [meta["norm"], meta["ctf"]] == [dict(zip(prep[::2], prep[1::2])).get(k, d)
                                           for k, d in (("--norm", "patch"), ("--ctf", "flip"))]
    out = "option" + prep[1]
    assert main(["denoise", "mics.star", "-m", "option.pt", "-o", out, "--tile", "128"]) == 0
    assert np.isfinite(mrcfile.read(f"{out}/m0_DW.mrc")).all()
    assert main(["snr", "mics.star", "-m", "option.pt", "-o", "option.star"]) == 0
    flip_back = main(["particles", "ptcls.star", "-m", "option.pt", "-o", out + "p", "--flip-back"])
    assert flip_back == (0 if meta["ctf"] == "flip" else 1)


def test_ssnr_estimate(tmp_path):
    """White signal seen through a CTF with white noise of 4 times its power: SSNR 0.25."""
    rng = np.random.default_rng(0)
    df = star.parse_star(str(tmp_path / write_ctf_data(tmp_path, rng)))
    step, ssnr = T.estimate_ssnr(df, T.half_paths(df, ("DW", "EVN", "ODD")), 2 * APIX, window=128)
    assert np.isclose(step, 1 / (128 * APIX)) and len(ssnr) == 65
    assert np.allclose(ssnr[8:], 0.25, atol=0.1)


def write_ctf_data(d, rng, n=4, size=512):
    s, a = image.freq_grid((size, size), APIX)
    c = image.ctf(s, a, torch.tensor([12000, 11500, 20, 0, 300, 0.07, 2.7]))
    with open(d / "ctf.star", "w") as f:
        f.write(MIC_STAR)
        for i in range(n):
            signal = image.irfft2(image.rfft2(torch.from_numpy(rng.standard_normal((size, size))).float()) * c,
                                  (size, size)).numpy()
            for tag in ("EVN", "ODD"):
                write(d / f"c{i}_{tag}.mrc", signal + 2 * rng.standard_normal((size, size)))
            f.write(f"{d}/c{i}_DW.mrc {CTF}\n")
    return "ctf.star"


def test_training_denoises(trained, data):
    """The trained model must recover the clean signal better than the input does."""
    _, meta = load_model(trained)
    assert (meta["max_resolution"], meta["ctf"], meta["norm"], meta["window"]) == (RES, "flip", "patch", 192)
    assert main(["denoise", "mics.star", "-m", trained, "-o", "denoised", "--flip-back",
                 "--tile", "128", "--overlap", "32"]) == 0
    out = mrcfile.read("denoised/m0_DW.mrc")
    noisy = mrcfile.read("mics/m0_DW.mrc")
    assert out.shape == noisy.shape
    s = data["signals"][0]
    cc_noisy = np.corrcoef(s.ravel(), noisy.ravel())[0, 1]
    cc_out = np.corrcoef(s.ravel(), out.ravel())[0, 1]
    assert cc_out > cc_noisy + 0.2, (cc_noisy, cc_out)
    with mrcfile.open("denoised/m0_DW.mrc") as mrc:
        assert np.isclose(float(mrc.voxel_size.x), APIX)
    df = star.parse_star("denoised/mics.star")
    assert list(df[Relion.MICROGRAPH_NAME]) == [f"denoised/m{i}_DW.mrc" for i in range(4)]
    assert np.allclose(df[Relion.DEFOCUSU], 12000)


def test_denoise_options(trained, data):
    """Half-sum averaging, test-time averaging and 16-bit output all give a
    denoised image close to the default one."""
    base = ["denoise", "mics.star", "-m", trained, "--flip-back", "--tile", "128", "--overlap", "32"]
    assert main(base + ["-o", "plain"]) == 0
    ref = mrcfile.read("plain/m0_DW.mrc")
    for name, options in (("halves", ["--average-halves"]), ("tta", ["--tta"]), ("f16", ["--float16"])):
        assert main(base + ["-o", name] + options) == 0
        out = mrcfile.read(f"{name}/m0_DW.mrc")
        assert np.corrcoef(out.ravel(), ref.ravel())[0, 1] > 0.8, name
    assert mrcfile.read("f16/m0_DW.mrc").dtype == np.float16
    assert np.allclose(mrcfile.read("f16/m0_DW.mrc"), ref, atol=1e-2)
    assert main(base + ["-o", "bad", "--deconvolve"]) == 1  # Not with --flip-back.
    assert main(base[:4] + ["-o", "deconvolved", "--deconvolve"]) == 0
    assert np.isfinite(mrcfile.read("deconvolved/m0_DW.mrc")).all()


def test_refuses_to_overwrite_input(trained, caplog):
    assert main(["denoise", "mics.star", "-m", trained, "-o", "mics"]) == 1
    assert "overwrite" in caplog.text


def test_particles(trained, data):
    assert main(["particles", "ptcls.star", "-m", trained, "-o", "ptcls", "--flip-back"]) == 0
    df = star.parse_star("ptcls/ptcls.star")
    assert list(df[Relion.IMAGE_NAME]) == ["000001@ptcls/a.mrcs", "000002@ptcls/a.mrcs",
                                           "000001@ptcls/b.mrcs", "000003@ptcls/a.mrcs"]
    # mrcfile returns a one-image stack as 2D.
    a, b = (mrcfile.read(f"ptcls/{n}.mrcs").reshape(-1, BOX, BOX) for n in "ab")
    assert a.shape == (3, BOX, BOX) and b.shape == (1, BOX, BOX)
    boxes = data["boxes"]
    # Each output is the denoised version of the particle the table named.
    for out, i in zip((a[0], a[1], a[2], b[0]), (3, 0, 5, 0)):  # b.mrcs is reversed: 8 -> box 0.
        cc = [np.corrcoef(out.ravel(), box.ravel())[0, 1] for box in boxes]
        assert int(np.argmax(cc)) == i
    # Particles 000001@a and 000008@b are the same box and must agree.
    # Not bitwise: on CUDA the result depends slightly on batch composition.
    assert np.allclose(a[1], b[0], atol=5e-3)
    with mrcfile.open("ptcls/a.mrcs") as mrc:
        assert mrc.is_image_stack() and np.isclose(float(mrc.voxel_size.x), APIX)
    assert main(["particles", "ptcls.star", "-m", trained, "-o", "ptcls16", "--float16", "--tta"]) == 0
    assert mrcfile.read("ptcls16/a.mrcs").dtype == np.float16


def test_snr_command(trained):
    assert main(["snr", "mics.star", "-m", trained, "-o", "snr.star", "--tile", "0"]) == 0
    df = star.parse_star("snr.star", augment=False)
    assert len(df) == 4
    assert np.all(df[snr.SNR_D] > df[snr.SNR_N])
    assert np.allclose(df[snr.SER], df[snr.VAR_S] / (df[snr.VAR_ND] + df[snr.VAR_B]), rtol=1e-4)
    spectra = np.load("snr_spectra.npz")
    assert spectra[snr.VAR_S].shape == (4, 96) and spectra["frequency"][-1] < 1 / RES
    assert main(["snr", "mics.star", "-m", trained, "-o", "snr_w.star", "--deconvolve", "--tta"]) == 0


def test_variance_estimators():
    """Known variances are recovered: var(S)=1, var(N)=4, var(Nd)=0.25, var(B)=0.09."""
    rng = np.random.default_rng(0)
    shape = (768, 768)
    normal = lambda: torch.from_numpy(rng.standard_normal(shape))
    s, bias = normal(), 0.3 * normal()
    m1, m2 = (s + 2 * normal() for _ in range(2))
    d1, d2 = (s + bias + 0.5 * normal() for _ in range(2))
    assert np.allclose(snr.variances(m1, m2, d1, d2), (1, 4, 0.25, 0.09), atol=0.02)
    rcov, freq = snr.ring_cov(192, 2.)
    spectral = torch.stack(snr.variances(m1, m2, d1, d2, cov=rcov)).numpy()
    assert freq[-1] < 0.25 and spectral.shape == (4, 96)
    # White images: every ring carries the overall variance.
    assert np.allclose(spectral[:, 5:].mean(axis=1), (1, 4, 0.25, 0.09), atol=0.03)


def test_no_ctf_model_needs_no_ctf(data, tmp_path):
    meta = dict(max_resolution=RES, ctf="none", norm="patch", window=192, ssnr=None)
    save_model(tmp_path / "m.pt", WAUNet(layers=1, blocks=1, filters=4), **meta)
    with open("noctf.star", "w") as f:
        f.write("\ndata_\nloop_\n_rlnMicrographName\nmics/m0_DW.mrc\n")
    out = str(tmp_path / "out")
    assert main(["denoise", "noctf.star", "-m", str(tmp_path / "m.pt"), "-o", out, "--merge"]) == 0
    assert mrcfile.read(os.path.join(out, "m0_DW.mrc")).shape == (N, N)  # Pixel size from header.
    save_model(tmp_path / "m.pt", WAUNet(layers=1, blocks=1, filters=4), **dict(meta, ctf="flip"))
    assert main(["denoise", "noctf.star", "-m", str(tmp_path / "m.pt"), "-o", out]) == 1
