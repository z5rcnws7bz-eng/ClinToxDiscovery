# Original locked-test outputs (MPS backend) — archived 2026-11-23

These are the locked held-out test results exactly as first produced by
notebook 14 on the PyTorch MPS backend. They are kept unchanged as the
provenance record of what was originally reported.

**The GINE rows in these files are not reproducible.** Rerunning the identical
protocol shows that MPS is non-deterministic for this model: with the seed held
fixed at 42, ten repeats spanned locked AUPRC 0.070-0.592 on the random
partition. The values here (random AUPRC 0.064, scaffold 0.150) sit in the
extreme low tail, and lie at or below 0 of 21 and 4 of 21 deterministic CPU
reruns respectively.

See `src/multiseed_gine_locked.py`, `results/gine_locked_multiseed_*.csv` and
section 4 of `PROJECT_STATUS.md`.

The XGBoost rows in these files are unaffected and reproduce exactly on CPU.
