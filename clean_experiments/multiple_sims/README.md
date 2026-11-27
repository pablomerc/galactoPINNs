# multiple_sims — PINN IV across the 7-sim FIRE-2 m12 suite

Extends `fire_sims` (single-sim m12i) to the seven public-release m12 hosts
transferred to Engaging: m12i, m12b, m12c, m12f, m12m, m12r, m12w
(snapshot 600, z=0, host principal frame).

**Question.** With pulsar-like noisy LOS accelerations (n = 50 / 200 / 500
sightlines, Donlon+2025 catalog noise, whitened-L1), how well does PINN IV
— NN + a FIXED analytic baseline — recover each galaxy, with

- `nfw` : the deliberately misspecified MW-tuned NFW (m=5.4e11, r_s=15.62), vs
- `bfe` : a well-specified Hernquist–Ostriker expansion (n,l ≤ 4) fit to
  that sim's own particle table?

**Deliverables** (make_tables.py → `results/tables.md`):
1. acceleration error in the sun sphere (`sun4`, r < 4 kpc of the Sun);
2. total-density error in an R = 3 kpc sphere at the Sun — enclosed mass
   via Gauss flux on a Fibonacci sphere vs the summed particle mass.

## Layout

| file | role |
|---|---|
| `simconfig.py`   | sim registry, cache/result paths (group storage), R=3 kpc |
| `truth_multi.py` | per-sim `prepare` / `build` / `bfe` — wraps `fire_sims/{fire_truth,fit_bfe}.py`, MW-tuned v_circ gate relaxed to a warning (tree-vs-brute + slope gates stay hard) |
| `run_multi.py`   | PINN IV driver, `--baseline {nfw,bfe}`, + density eval |
| `make_tables.py` | aggregation → tables.md + tidy CSVs (`--notify` posts to Discord) |
| `notify.py`      | Discord webhook helper (`~/.galacto_webhook`) |
| `smoke_test.py`  | end-to-end miniature run on a fake galaxy (no gizmo/tree) |
| `slurm/`         | one 12h CPU job per sim + dependent aggregate job |

Everything experimental (seeds, 30k pool, hetW noise, modes LOS/LOS+rho,
scaling, eval regions) is inherited **verbatim** from `fire_sims`, so the
m12i column here reproduces the existing arch-ladder IV numbers.

## Run

```bash
cd clean_experiments/multiple_sims
for s in m12i m12b m12c m12f m12m m12r m12w; do
  sbatch -J gp_$s --export=ALL,SIM=$s slurm/sim_pipeline.slurm
done
sbatch --dependency=afterany:<ids> slurm/aggregate.slurm
```

Caches (particle table ~2.5 GB/sim, truth, BFE coeffs) land in
`/orcd/data/mki_aryeh/001/pablomer/galactopinns_multisim/<sim>/` (group
storage — pool quota is nearly full). Stages are idempotent; resubmitting a
failed job resumes at the failed stage.
