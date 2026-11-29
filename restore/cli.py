# Copyright (C) 2018 Eugene Palovcak, Daniel Asarnow
# University of California, San Francisco
#
# The `restore` command: denoising cryo-EM images with a convolutional
# neural network trained on even/odd frame sums.
# See README and help text for usage information.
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
import sys

log = logging.getLogger("restore")


def load(args):
    """Model on the requested device, in evaluation mode, and its metadata."""
    from restore.model import get_device, load_model
    device = get_device(args.device)
    model, meta = load_model(args.model, device)
    log.info("Model for %.2f Å, CTF correction '%s', normalization '%s', on %s",
             meta["max_resolution"], meta["ctf"], meta["norm"], device)
    return model.eval(), meta


def log_gpu_memory():
    """Report peak GPU memory, which is what limits tile and batch sizes."""
    import torch
    if torch.cuda.is_available() and torch.cuda.max_memory_allocated():
        log.info("Peak GPU memory: %.1f GB", torch.cuda.max_memory_allocated() / 2 ** 30)


def write_star(df, star_path, outdir):
    """Write the output table into outdir under the input's file name."""
    from pyem import star
    path = os.path.join(outdir, os.path.basename(star_path))
    star.write_star(path, df.copy())  # write_star modifies its argument.
    log.info("Wrote %s", path)


def prepare(args):
    from pyem import star
    from restore import train
    from restore.model import get_device
    df = star.parse_star(args.input)
    train.prepare(df, args.output, args.halves, args.max_resolution, ctf=args.ctf, norm=args.norm,
                  validation=args.validation, seed=args.seed, device=get_device(args.device))


def train(args):
    from restore import train
    from restore.model import get_device
    train.train(args.input, args.output, init=args.init, resume=args.resume, epochs=args.epochs,
                steps=args.steps, batch_size=args.batch_size, lr=args.lr, loss=args.loss,
                noise_weight=args.noise_weight, augment=args.augment, amp=args.amp,
                device=get_device(args.device), load=args.load, workers=args.workers, seed=args.seed)
    log_gpu_memory()
    log.info("Wrote %s", args.output)


def denoise(args):
    from pyem import star
    from restore.denoise import denoise_micrographs
    df = star.parse_star(args.input)
    model, meta = load(args)
    df = denoise_micrographs(df, model, meta, args.output,
                             halves=args.halves if args.average_halves else None,
                             float16=args.float16, flip_back=args.flip_back,
                             deconvolve=args.deconvolve, merge=args.merge, width=args.width,
                             tile=args.tile, overlap=args.overlap, batch_size=args.batch_size,
                             amp=args.amp, tta=args.tta)
    log_gpu_memory()
    write_star(df, args.input, args.output)


def particles(args):
    from pyem import star
    from restore.denoise import denoise_particles
    df = star.parse_star(args.input)
    model, meta = load(args)
    if meta["ctf"] == "flip" and not (args.flip_back or args.deconvolve):
        log.info("Output particles are phase-flipped; use --flip-back if downstream "
                 "programs will apply CTF correction")
    df = denoise_particles(df, model, meta, args.output, flip_back=args.flip_back,
                           deconvolve=args.deconvolve, width=args.width,
                           batch_size=args.batch_size, float16=args.float16, amp=args.amp,
                           tta=args.tta)
    log_gpu_memory()
    write_star(df, args.input, args.output)


def snr(args):
    from pyem import star
    from restore.snr import SER, SNR_D, SNR_N, measure_snr
    import numpy as np
    df = star.parse_star(args.input)
    model, meta = load(args)
    table, spectra = measure_snr(df, model, meta, args.halves, deconvolve=args.deconvolve,
                                 tile=args.tile, overlap=args.overlap, batch_size=args.batch_size,
                                 amp=args.amp, tta=args.tta)
    out = args.output if args.output.endswith(".star") else args.output + ".star"
    star.write_star_table(out, table, table="data_snr", resort_fields=False)
    np.savez(out[:-5] + "_spectra.npz", **spectra)
    log.info("Median SNR: %.3g noisy, %.3g denoised; signal-to-error %.3g",
             table[SNR_N].median(), table[SNR_D].median(), table[SER].median())
    log.info("Wrote %s and %s", out, out[:-5] + "_spectra.npz")


def halves(text):
    tags = tuple(text.split(","))
    if len(tags) != 3 or not all(tags):
        raise ValueError("expected three comma-separated tags, e.g. DW,EVN,ODD")
    return tags


def parser():
    import argparse
    from restore.image import CTF_MODES
    from restore.train import LOSSES, NORMS
    p = argparse.ArgumentParser(
        prog="restore", description="Denoise cryo-EM images with a convolutional neural network.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--loglevel", "-l", default="INFO", help="Logging level (default: INFO)")

    gpu = argparse.ArgumentParser(add_help=False)
    gpu.add_argument("--device", default="auto",
                     help="auto, cuda, cuda:N, mps or cpu. auto prefers CUDA, then Metal, then CPU")

    half = argparse.ArgumentParser(add_help=False)
    half.add_argument("--halves", type=halves, default="DW,EVN,ODD", metavar="FULL,EVEN,ODD",
                      help="Tag in the micrograph file names, and the tags that replace it in the "
                           "even and odd half-sums. The default matches MotionCor2 -SplitSum 1")

    tiles = argparse.ArgumentParser(add_help=False)
    tiles.add_argument("--tile", type=int, default=512,
                       help="Denoise micrographs in tiles of this many (binned) pixels, which "
                            "bounds GPU memory. 0 denoises each micrograph whole (default: 512)")
    tiles.add_argument("--overlap", type=int, default=64,
                       help="Overlap between neighbouring tiles in pixels (default: 64)")
    tiles.add_argument("--batch-size", "-b", type=int, default=4,
                       help="Tiles per forward pass (default: 4)")

    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--model", "-m", required=True, help="Trained model from `restore train`")
    run.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                     help="Run the network in half precision on CUDA, which is faster and gives "
                          "the same result (default: on)")
    run.add_argument("--tta", action="store_true",
                     help="Average the results for the 8 rotations and reflections of each "
                          "image. Takes 8 times as long")
    run.add_argument("--deconvolve", action="store_true",
                     help="Deconvolve the CTF after denoising with a Wiener filter built from "
                          "the SSNR of the training data. For models trained with --ctf flip")

    post = argparse.ArgumentParser(add_help=False)
    post.add_argument("--flip-back", action="store_true",
                      help="Undo the phase flip after denoising, for programs that apply their "
                           "own CTF correction (RELION, cryoSPARC, cisTEM)")
    post.add_argument("--float16", action="store_true",
                      help="Write 16-bit floating point MRC files (mode 12), half the size")
    post.add_argument("--width", type=float, default=2.,
                      help="Width in Å of the soft low-pass edge that ends at the model's "
                           "resolution limit, e.g. from 6.5 Å to 4.5 Å (default: 2)")

    s = sub.add_parser("prepare", parents=[common, gpu, half],
                       help="Cut even/odd half-sums into training patches")
    s.add_argument("input", help="Micrograph STAR file with CTF parameters")
    s.add_argument("--output", "-o", required=True, help="Training data file to write (HDF5)")
    s.add_argument("--max-resolution", "-r", type=float, default=4.5,
                   help="Finest resolution to restore, in Å. Images are Fourier-cropped to half "
                        "this pixel size (default: 4.5)")
    s.add_argument("--ctf", choices=CTF_MODES, default="flip",
                   help="CTF correction before denoising: phase flipping, Wiener deconvolution "
                        "with the SSNR measured from the half-sums, or none (default: flip)")
    s.add_argument("--norm", choices=NORMS, default="patch",
                   help="Intensity scaling. patch: z-score every training patch, and whole "
                        "micrographs when denoising. global: z-score whole micrographs in both. "
                        "local: z-score over a sliding window in both (default: patch)")
    s.add_argument("--validation", type=float, default=0.1, metavar="FRACTION",
                   help="Fraction of the micrographs held out for validation; they are listed "
                        "in <output>_val.star (default: 0.1)")
    s.add_argument("--seed", type=int, default=0, help="Seed for choosing the validation set")
    s.set_defaults(func=prepare)

    s = sub.add_parser("train", parents=[common, gpu], help="Train a denoising model")
    s.add_argument("input", help="Training data from `restore prepare`")
    s.add_argument("--output", "-o", required=True,
                   help="Model file to write (.pt); updated after every epoch")
    s.add_argument("--init", "-i", help="Start from the weights of this trained model")
    s.add_argument("--resume", action="store_true",
                   help="Continue the interrupted run that wrote the output file, up to --epochs")
    s.add_argument("--epochs", type=int, default=100, help="Number of epochs (default: 100)")
    s.add_argument("--steps", type=int, default=500, help="Batches per epoch (default: 500)")
    s.add_argument("--batch-size", "-b", type=int, default=10, help="Patches per batch (default: 10)")
    s.add_argument("--lr", type=float, default=1e-4,
                   help="Initial learning rate, halved after each quarter of training (default: 1e-4)")
    s.add_argument("--loss", choices=LOSSES, default="l2",
                   help="Error between output and target: squared (l2), absolute (l1), or "
                        "squared and weighted by CTF^2 in Fourier space (ctf) (default: l2)")
    s.add_argument("--noise-weight", type=float, default=1.,
                   help="Weight of residual noise relative to bias in the loss. Below 1 the "
                        "output is noisier and less biased, above 1 smoother. Values other than "
                        "1 double the training time (default: 1)")
    s.add_argument("--no-augment", dest="augment", action="store_false",
                   help="Do not rotate, flip or swap the patch pairs at random")
    s.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                   help="Mixed precision on CUDA, which takes half the time and memory "
                        "(default: on)")
    s.add_argument("--load", choices=("gpu", "ram", "disk"), default="gpu",
                   help="Where to hold the training patches: on the training device, in main "
                        "memory, or on disk for data sets that fit in neither (default: gpu)")
    s.add_argument("--workers", type=int, default=2,
                   help="Data loading processes with --load disk (default: 2)")
    s.add_argument("--seed", type=int, default=0, help="Seed for initial weights and batches")
    s.set_defaults(func=train)

    s = sub.add_parser("denoise", parents=[common, gpu, run, post, half, tiles], help="Denoise micrographs")
    s.add_argument("input", help="Micrograph STAR file")
    s.add_argument("--output", "-o", required=True,
                   help="Directory for denoised micrographs and their STAR file")
    s.add_argument("--merge", action="store_true",
                   help="Fill frequencies beyond the model's resolution with the noisy image "
                        "instead of zeros")
    s.add_argument("--average-halves", action="store_true",
                   help="Denoise the even and odd half-sums (see --halves) separately and add "
                        "them, so the network sees the dose it was trained on")
    s.set_defaults(func=denoise)

    s = sub.add_parser("particles", parents=[common, gpu, run, post], help="Denoise extracted particles")
    s.add_argument("input", help="Particle STAR file referring to particle stacks")
    s.add_argument("--output", "-o", required=True,
                   help="Directory for denoised stacks and their STAR file")
    s.add_argument("--batch-size", "-b", type=int, default=64,
                   help="Particles per forward pass (default: 64)")
    s.set_defaults(func=particles)

    s = sub.add_parser("snr", parents=[common, gpu, run, half, tiles],
                       help="Estimate signal, noise and bias before and after denoising")
    s.add_argument("input", help="Micrograph STAR file; even/odd half-sums must exist")
    s.add_argument("--output", "-o", required=True,
                   help="STAR file to write; ring spectra go to <name>_spectra.npz")
    s.set_defaults(func=snr)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.loglevel.upper()),
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    import torch
    from restore.image import threads
    torch.set_num_threads(threads())  # Not every core of a shared node.
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as e:
        log.error("%s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
