# UCSF restore

`restore` denoises cryogenic electron microscopy images with a convolutional
neural network. The network is trained on your own data: pairs of images of
the same field, made by summing the even and the odd movie frames, teach it to
separate signal from noise without any clean reference
([Palovcak et al., IUCrJ 2021](https://doi.org/10.1107/S2052252520013184)).

![Restored proteasomes](https://github.com/eugenepalovcak/restore/blob/master/proteasomes_restored.png)

## Installation

`restore` needs Python 3.10 or newer and [PyTorch](https://pytorch.org). It
runs on NVIDIA GPUs (CUDA), Apple silicon (Metal) and, slowly, on CPUs.

```bash
conda create -n restore -c conda-forge python=3.12 pytorch
conda activate restore
git clone https://github.com/eugenepalovcak/restore
pip install ./restore
```

This installs the `restore` command and Daniel Asarnow's
[pyem](https://github.com/asarnow/pyem), which handles STAR files and CTFs.
For CUDA, install the PyTorch build that matches your driver; see the PyTorch
website.

## Usage

Run every command from the directory that the paths in your STAR files are
relative to (the RELION project directory). `restore <command> --help` lists
all options.

### 1. Prepare training data

You need a micrograph STAR file with CTF parameters and, beside each
micrograph, its even and odd half-sums. MotionCor2 and MotionCor3 write these
with `-SplitSum 1`, as `*_DW.mrc`, `*_EVN.mrc` and `*_ODD.mrc`. A few hundred
micrographs are enough.

```bash
restore prepare micrographs.star -o patches.h5 --max-resolution 4.5
```

`--max-resolution` sets the finest detail the model restores. Images are
binned so that this is the Nyquist frequency. If your half-sums are named
differently, give the three tags with `--halves FULL,EVEN,ODD`.

A tenth of the micrographs is held out for validation (`--validation`) and
listed in `patches_val.star`. Two options change what the network sees, and
are recorded in the patch file and the model so that later commands follow:

- `--ctf flip|wiener|none`: phase flipping (default), Wiener deconvolution
  with the spectral SNR measured from the half-sums, or no CTF correction.
- `--norm patch|global|local`: how intensities are scaled; see
  `restore prepare --help`.

### 2. Train

```bash
restore train patches.h5 -o model.pt
```

The defaults (100 epochs of 500 batches) follow the paper. On NVIDIA GPUs
training and denoising use mixed precision, which nearly halves time and
memory without changing the result (`--no-amp` turns it off). The model file
is updated after every epoch, with the validation loss in the log, and holds
what `--resume` needs to continue an interrupted run exactly.

- `--loss l2|l1|ctf` chooses the error between output and target.
- `--noise-weight` trades residual noise against bias; below 1 keeps more
  detail and more noise.
- `--load gpu|ram|disk` says where the patches are held. The default keeps
  them on the GPU, which is fastest; use `disk` if they do not fit in memory.

### 3. Denoise micrographs

```bash
restore denoise micrographs.star -m model.pt -o Denoised
```

Denoised micrographs go to `Denoised/` with a STAR file that points at them.
They have the size and pixel size of the originals. Micrographs are processed
in overlapping tiles, so GPU memory does not depend on their size; lower
`--tile` or `--batch-size` if memory runs out.

- `--flip-back` undoes the phase flip, for programs that do their own CTF
  correction (RELION, cryoSPARC, cisTEM).
- `--deconvolve` applies a Wiener filter after denoising instead, for viewing.
- `--merge` fills frequencies beyond the model's resolution with the original
  noisy image instead of leaving them empty.
- `--average-halves` denoises the even and odd half-sums separately and adds
  them, so the network sees images at the dose it was trained on.
- `--tta` averages over the 8 rotations and reflections of each image.
- `--float16` writes 16-bit MRC files, half the size.

### 4. Denoise particles

```bash
restore particles particles.star -m model.pt -o DenoisedParticles --flip-back
```

This denoises extracted particle stacks with a model trained on micrographs,
one box at a time, and writes new stacks and a STAR file. It needs far less
memory than denoising whole micrographs. Use the result for picking,
classification and inspection; reconstruct from the original particles (see
the paper).

### 5. Measure the improvement

```bash
restore snr patches_val.star -m model.pt -o snr.star
```

This estimates the signal-to-noise ratio before and after denoising from the
even/odd half-sums, the bias the denoiser introduces, and the ratio of signal
to total error (noise plus bias). Use the held-out micrographs, as here, for
figures that are not flattered by training. Per-micrograph values go to
`snr.star` and per-frequency curves to `snr_spectra.npz`.

## Changes in version 0.3

- Fourier transforms, CTF and filtering run on the GPU, and the network runs
  in mixed precision by default. Denoising is 4 to 6 times faster.
- A tenth of the micrographs is held out for validation by default, and
  training can be resumed exactly with `--resume`.
- New options: `prepare --ctf wiener`, `prepare --norm`, `train --loss`,
  `train --noise-weight`, `--deconvolve`, `--average-halves`, `--tta` and
  `--float16`. `--no-phaseflip` is now `--ctf none`.
- `restore snr` reports variances as fractions of the noisy image's variance,
  and the signal-to-error ratio.
- Patch files from 0.2 must be prepared again; models from 0.2 still load.

## Changes from version 0.1

Version 0.1 used TensorFlow 1 and three scripts (`train.py`, `denoise.py`,
`measure_snr.py`). Models trained with it cannot be loaded and must be
retrained. Besides the new command, a few things behave differently:

- Training and denoising now filter images identically, with a true band-pass.
- Phase shifts from phase plates are read from the STAR file.
- Output goes to a directory you name; inputs are never overwritten.
- Denoised images are on the intensity scale of the input, not z-scored.
- Training rotates, flips and swaps patch pairs at random (`--no-augment`
  turns this off).

## Development

```bash
pip install -e ".[test]"
pytest
```
