"""End-to-end tests on synthetic data: every subcommand, through the CLI."""
import os
import h5py
import mrcfile
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from pyem import star
from pyem.star import Relion
from restore import snr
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
    """Three micrographs with shared signal and independent noise in the
    even and odd halves, and two particle stacks cut from the first."""
    d = tmp_path_factory.mktemp("data")
    cwd = os.getcwd()
    os.chdir(d)  # STAR paths are relative to the working directory.
    rng = np.random.default_rng(0)
    os.mkdir("mics")
    signals = []
    with open("mics.star", "w") as f:
        f.write(MIC_STAR)
        for i in range(3):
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


@pytest.fixture(scope="module")
def trained(data):
    assert main(["prepare", "mics.star", "-o", "patches.h5", "-r", str(RES)]) == 0
    assert main(["train", "patches.h5", "-o", "model.pt", "--epochs", "4", "--steps", "40",
                 "--batch-size", "4", "--lr", "5e-4", "--workers", "0"]) == 0
    return "model.pt"


def test_prepare(trained):
    with h5py.File("patches.h5") as f:
        assert f["even"].shape == f["odd"].shape == (3 * 4, 192, 192)  # 256 px binned -> 2x2.
        assert f.attrs["max_resolution"] == RES and f.attrs["phaseflip"]
        assert np.allclose(f["even"][:].std(axis=(1, 2)), 1, atol=1e-4)
        # Halves share signal: patches correlate, but are not identical.
        cc = np.corrcoef(f["even"][0].ravel(), f["odd"][0].ravel())[0, 1]
        assert 0.05 < cc < 0.9


def test_missing_halves_fail_early(data, caplog):
    assert main(["prepare", "mics.star", "-o", "bad.h5", "--halves", "DW,EVEN,ODD"]) == 1
    assert "not found" in caplog.text and not os.path.exists("bad.h5")


def test_schedule():
    assert [learning_rate_factor(e, 100) for e in (0, 24, 25, 50, 75, 99)] == [1, 1, .5, .25, .125, .125]


def test_training_denoises(trained, data):
    """The trained model must recover the clean signal better than the input does."""
    _, meta = load_model(trained)
    assert meta == dict(max_resolution=RES, phaseflip=True)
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
    assert list(df[Relion.MICROGRAPH_NAME]) == [f"denoised/m{i}_DW.mrc" for i in range(3)]
    assert np.allclose(df[Relion.DEFOCUSU], 12000)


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


def test_snr_command(trained):
    assert main(["snr", "mics.star", "-m", trained, "-o", "snr.star", "--tile", "0"]) == 0
    df = star.parse_star("snr.star", augment=False)
    assert len(df) == 3
    assert np.all(df[snr.SNR_D] > df[snr.SNR_N])
    spectra = np.load("snr_spectra.npz")
    assert spectra[snr.VAR_S].shape == (3, 96) and spectra["frequency"][-1] < 1 / RES


def test_variance_estimators():
    """Known variances are recovered: var(S)=1, var(N)=4, var(Nd)=0.25, var(B)=0.09."""
    rng = np.random.default_rng(0)
    shape = (768, 768)
    s, bias = rng.standard_normal(shape), 0.3 * rng.standard_normal(shape)
    m1, m2 = (s + 2 * rng.standard_normal(shape) for _ in range(2))
    d1, d2 = (s + bias + 0.5 * rng.standard_normal(shape) for _ in range(2))
    assert np.allclose(snr.variances(m1, m2, d1, d2), (1, 4, 0.25, 0.09), atol=0.02)
    rcov, freq = snr.ring_cov(192, 2.)
    spectral = np.array(snr.variances(m1, m2, d1, d2, cov=rcov))
    assert freq[-1] < 0.25 and spectral.shape == (4, 96)
    # White images: every ring carries the overall variance.
    assert np.allclose(spectral[:, 5:].mean(axis=1), (1, 4, 0.25, 0.09), atol=0.03)


def test_no_phaseflip_model_needs_no_ctf(data, tmp_path):
    save_model(tmp_path / "m.pt", WAUNet(layers=1, blocks=1, filters=4), max_resolution=RES, phaseflip=False)
    with open("noctf.star", "w") as f:
        f.write("\ndata_\nloop_\n_rlnMicrographName\nmics/m0_DW.mrc\n")
    out = str(tmp_path / "out")
    assert main(["denoise", "noctf.star", "-m", str(tmp_path / "m.pt"), "-o", out, "--merge"]) == 0
    assert mrcfile.read(os.path.join(out, "m0_DW.mrc")).shape == (N, N)  # Pixel size from header.
    save_model(tmp_path / "m.pt", WAUNet(layers=1, blocks=1, filters=4), max_resolution=RES, phaseflip=True)
    assert main(["denoise", "noctf.star", "-m", str(tmp_path / "m.pt"), "-o", out]) == 1
