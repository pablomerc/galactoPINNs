#!/usr/bin/env python
"""The realistic-noise models on clean_data's lines of sight (Sun-GC line, +-7 and +-14 deg), post hoc.

clean_data/eval_lines.py's model stage, unchanged, on this run's params pickles: both stored
models of every member, 'chi' (the chi-stop snapshot, the paper rule) and 'end' (epoch 2500),
each gated on the 0-deg line against this run's shard (flux_line_chi / flux_line_end). The model
context is train_clean.py's, byte-identical to the vendored train_clean_645d0c99.py (asserted).
Truth and NFW alone are the clean run's (inputs/truth_lines.npz, results/lines/nfw_alone.npz):
the labels' noise does not change either.
  -> results/lines/n{n:04d}_c{c0:03d}-{c1:03d}.npz  (keys flux_chi, flux_end; skipped if current)
Run by slurm/lines.sbatch from the galactoPINNs repo root.
"""
import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parent / "clean_data"
sys.path.insert(0, str(CLEAN))
import eval_lines as EL                                     # noqa: E402

PARAMS_DIR = Path("/orcd/data/mki_aryeh/001/pablomer/galactopinns_realistic_noise/params")
VARIANTS = (("chi", "state_chi", "flux_line_chi"), ("end", "state_end", "flux_line_end"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--params-dir", type=Path, default=PARAMS_DIR)
    ap.add_argument("--outdir", type=Path, default=HERE / "results" / "lines")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()   # noqa: E731
    assert sha(CLEAN / "train_clean.py") == sha(HERE / "train_clean_645d0c99.py"), \
        "clean_data/train_clean.py differs from the vendored copy this run was trained with"
    EL.model_stage(args.params_dir, args.outdir, args.batch, shards_dir=HERE / "results" / "shards",
                   variants=VARIANTS, nfw=False)


if __name__ == "__main__":
    main()
