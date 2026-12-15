# Project Status Report — AI Drug Discovery / ClinTox Molecular ML

Audit date: 2026-11-23
Auditor: automated code/results review of `~/Documents/AI-Drug-Discovery-ClinTox`
Scope: all notebooks, results tables, figures, and paper drafts present on disk.

---

## 1. One-paragraph summary

This is a genuinely well-run computational benchmarking study, considerably
further along than a typical undergraduate symposium project. The full pipeline
— data audit, molecular standardization, feature generation, four model
architectures, repeated and nested validation, similarity analysis, calibration,
error analysis, sensitivity analyses, a pre-registered locked held-out test, and
bootstrap uncertainty — is built and has been executed end to end. 15 notebooks
ran, 48 results tables and 24 figures exist, and the validation discipline
(frozen partitions, locked test opened once, OECD/TRIPOD+AI/PROBAST+AI framing)
is better than much of the published molecular-ML literature. The core problem
is not missing work; it is that **one headline result is not trustworthy as
currently computed**, and the write-up layer (README, requirements, research log,
`src/`, references, Results/Discussion sections) is empty.

**Readiness:** roughly 80% toward a strong symposium poster, roughly 55% toward a
submittable manuscript. The October collaborator brief estimated 60–65% / 40–45%;
the work completed since then (GNN, locked test, bootstrap, sensitivity analyses)
justifies the increase.

---

## 2. What exists

### Data
| Item | Status |
|---|---|
| `data/raw/clintox.csv` | 1,484 raw records, present |
| `data/processed/clintox_benchmark_faithful.csv` | 1,480 RDKit-valid records |
| `data/processed/clintox_structure_consistent.csv` | 1,442 records (primary dataset) |

Dataset audit is complete and the findings are real and non-trivial:
4 RDKit-invalid records, 19 duplicated canonical structures, and **all 19
duplicate groups carry contradictory CT_TOX labels**. 783 unique Bemis–Murcko
scaffolds, 600 of them singletons (76.6%), 129 acyclic molecules. 14
multi-fragment records, all of which are CT_TOX-positive. Class balance after
cleaning: 1,349 negative / 93 positive (6.45%).

### Code
15 notebooks, `01` through `15`, all executed. Notebook topics: data audit,
standardization, features, logistic regression, repeated validation, random
forest, XGBoost, classical comparison, similarity, calibration, error analysis,
robustness/sensitivity, GINE graph neural network, locked held-out test, results
synthesis.

### Results and figures
48 CSV result tables in `results/`, 24 PNG figures in `figures/` at
~2,600×1,600 px (adequate for large-format printing). A publication figure
manifest already nominates five figures.

### Writing
- `paper/00_reporting_and_validation_framework.md` — complete, 286 lines,
  genuinely strong OECD / TRIPOD+AI / PROBAST+AI mapping.
- `paper/02_methods.md` — complete, 853 lines, detailed and careful.
- Everything else is missing (see §5).

---

## 3. Headline results (verified against the saved tables)

Locked held-out test, opened once, 145 (random) / 144 (scaffold) molecules,
10 positives each:

| Model | Split | AUROC | AUPRC | AUPRC 95% CI | AUPRC ÷ prevalence |
|---|---|---|---|---|---|
| XGBoost | Random | 0.794 | 0.523 | 0.257–0.790 | 7.58× |
| XGBoost | Scaffold | 0.904 | 0.392 | 0.240–0.720 | 5.64× |
| GINE | Random | 0.449 | 0.064 | 0.057–0.111 | 0.93× |
| GINE | Scaffold | 0.766 | 0.150 | 0.112–0.277 | 2.16× |

Development-stage repeated validation (50 evaluations per model):

| Model | Random AUROC | Scaffold AUROC | Random AUPRC | Scaffold AUPRC |
|---|---|---|---|---|
| Logistic Regression | 0.825 | 0.818 | 0.441 | 0.401 |
| Random Forest | 0.827 | 0.829 | 0.400 | 0.385 |
| XGBoost | 0.862 | 0.858 | 0.462 | 0.433 |
| GINE (nested 5-fold) | 0.877 | 0.843 | 0.446 ± 0.190 | 0.358 ± 0.097 |

Two clean, well-supported sensitivity findings:

- **Conflicting-label removal** raised AUPRC by +0.081 (random) and +0.035
  (scaffold). Data curation produced a larger effect than switching model family.
- **Chirality encoding** raised AUPRC by +0.018 (random) and +0.036 (scaffold) —
  i.e. stereochemistry mattered roughly twice as much under the harder,
  scaffold-separated evaluation.

Calibration (XGBoost): Brier skill score 0.151 (random) / 0.106 (scaffold) —
positive, so better than the base rate, but modest.

---

## 4. The GNN result — investigated and resolved

**Status: run on 2026-11-23. The original locked GINE numbers do not replicate.**
See `src/multiseed_gine_locked.py`, `results/gine_locked_multiseed_*.csv`,
`figures/gine_locked_seed_variance.png`.

### 4.0 What the reruns found

Rerunning the locked protocol completely unchanged — same frozen partitions,
same architecture, same hyperparameters, same fixed epoch counts — and varying
only the seed, across 21 runs on a deterministic CPU backend:

| Partition | Reported | Rerun mean ± SD | Rerun range | Runs ≤ reported |
|---|---|---|---|---|
| Random | 0.064 | **0.365 ± 0.135** | 0.140 – 0.632 | 0 / 21 |
| Scaffold | 0.150 | **0.267 ± 0.110** | 0.097 – 0.479 | 4 / 21 |

No rerun collapsed. The reported random-split value lies below every one of the
21 reproducible runs.

**The cause is the compute backend, not the seed.** On CPU this pipeline is
bit-reproducible: repeated runs at seed 42 give byte-identical metrics. On the
PyTorch MPS backend — which notebook 14 used, via
`torch.device("mps" if torch.backends.mps.is_available() else "cpu")` — it is
not. Ten repeats **with the seed held fixed at 42** gave:

- random partition: AUPRC 0.070 – 0.592 (mean 0.407)
- scaffold partition: AUPRC 0.121 – 0.544 (mean 0.290)

The first MPS run in a fresh process produced AUROC 0.457 / AUPRC 0.070, which
is almost exactly the reported locked value (0.449 / 0.064) — and that run was
also twice as slow as the rest, consistent with first-call MPS
compilation/warm-up. I am not claiming that mechanism as established; what is
established is that seeding does not pin this model on MPS, and that the
reported figure sits in the extreme low tail of what the same seed produces.

### 4.1 What this changes

- The claim that fingerprints outperform graph networks is **withdrawn**.
  XGBoost still leads on point estimates (0.523 / 0.392 versus rerun means of
  0.365 / 0.267), but with this much training variance and ten positives per
  partition, that ordering is not established.
- The paired bootstrap comparison is **invalid as computed**: it resamples the
  test set only, so it cannot capture training-run variance, which dominates.
- `results/publication_key_scientific_findings.csv` has been rewritten
  accordingly. The six findings that do not involve the GNN are unchanged.
- **Every classical result is unaffected.** Logistic Regression, Random Forest
  and XGBoost are deterministic here; their numbers reproduce exactly.

### 4.2 What this does not excuse

The original run was not wrong because of bad luck alone. It was trained once,
at a fixed epoch count, with no validation set and no early stopping, on a
non-deterministic backend, and the result was reported without a replication
check. Any one of those guards would have caught it. That is the lesson worth
putting in the manuscript.

### 4.3 Historical note — the original diagnosis

*(Kept for the record; superseded by 4.0 above.)*

The locked GINE random-split result is a degenerate training run

`results/publication_key_scientific_findings.csv` currently states that
"Development-stage GINE performance did not translate reliably to the random
held-out test" and that a paired bootstrap "favored XGBoost over GINE". **This
should not go on a poster or in a manuscript as a scientific finding.**

Inspecting the saved predictions in
`results/locked_gine_random_test_predictions.csv`:

- Mean predicted probability across all 145 molecules: **0.0044**
- Predicted probability assigned to **all ten** CT_TOX-positive molecules:
  **0.0000** (to four decimal places)
- Maximum probability anywhere in the set: 0.355

The model collapsed to the negative class entirely. This happened *despite* a
`pos_weight` of roughly 14.5 in the loss, which should have pushed hard in the
opposite direction. That is the signature of a failed optimization run, not of a
molecular-representation effect.

The same architecture, trained by the same function on the same day, produced a
sane distribution on the scaffold split (positives spread 0.007–0.636, AUROC
0.766). An architecture does not succeed on the harder split and fail on the
easier one. One of the two runs is noise.

### 4.2 Why it happened

The locked GINE was trained **once, at a fixed epoch count, with a single seed**
(`train_locked_gine(..., epochs=37, seed=42)` for random;
`epochs=26, seed=42` for scaffold), with no validation set and no early stopping.

Those epoch counts were taken from the nested CV folds — a defensible,
pre-specified choice. But the nested folds themselves selected epochs of
**47, 91, 37, 29, 36** (random) and **38, 26, 10, 55, 20** (scaffold). A
three-to-nine-fold spread in the optimal stopping point means the optimum is
highly unstable, and a single fixed-epoch run is a coin flip. Nested GINE AUPRC
per fold ranged 0.179–0.646 — SD 0.190, which is about 40% of the mean.

### 4.3 What this does and does not invalidate

- **Does not invalidate:** the XGBoost locked-test results, the dataset-curation
  finding, the chirality finding, the AUROC-vs-AUPRC finding, the similarity and
  calibration analyses. These are solid.
- **Does invalidate:** any claim that fingerprints beat graph neural networks,
  and the paired-bootstrap comparison. The bootstrap resamples the *test set*
  only; it does not capture training-run variance, so its confidence interval is
  far too narrow for a comparison whose dominant source of variance is retraining.
- **On development data, GINE and XGBoost were comparable** (nested random AUPRC
  0.446 vs 0.462). The "GNN is worse" story exists only in the locked test, and
  only because of this one run.

### 4.4 Other, smaller issues

- **Sensitivity is 0.40–0.50.** At the operating threshold used in the error
  analysis, the model misses half of the toxic compounds (random: 4 TP / 6 FN;
  scaffold: 5 TP / 5 FN). Specificity is 0.956. This must be stated plainly;
  it is the honest limit on practical utility.
- **Ten positives per test partition.** Every locked-test confidence interval is
  very wide (XGBoost random AUPRC 0.257–0.790). No two locked-test numbers can
  be meaningfully ranked against each other.
- **Two notebooks contain stale error outputs** — `05_repeated_validation.ipynb`
  cell 11 and `14_locked_heldout_test_evaluation.ipynb` cell 18, both
  `NameError` from a QC cell run before its dependency. Execution counts are
  otherwise monotonic, so the saved results are not corrupted by this; but the
  notebooks are not currently clean top-to-bottom reproductions, which a
  reviewer will notice.
- **No environment specification.** `requirements.txt` is empty, so the exact
  versions of RDKit, XGBoost, PyTorch and PyTorch Geometric that produced these
  numbers are unrecorded. This is the single biggest reproducibility gap.

---

## 5. Empty files and missing pieces

| Path | State | Needed for |
|---|---|---|
| `README.md` | empty (0 bytes) | repo credibility, funding reviewers |
| `requirements.txt` | **written 2026-11-23** | reproducibility — done |
| `research_log.md` | empty (0 bytes) | decision log promised in the brief |
| `src/` | holds `multiseed_gine_locked.py` | reproducibility analysis |
| `references/` | empty directory | literature matrix, Zotero export |
| `paper/01_introduction.md` | does not exist | manuscript |
| `paper/03_results.md` | does not exist | manuscript |
| `paper/04_discussion.md` | does not exist | manuscript |
| `paper/05_limitations.md` | does not exist | manuscript |
| abstract | does not exist | symposium submission |

Also missing: any poster template or symposium requirements document. Nothing of
that kind exists in the project folder or elsewhere on this Mac — the only
related file found was the October `ClinTox_Project_Collaborator_Brief.docx` in
`~/Downloads`, which predates the GNN and locked-test work. The poster drafted
alongside this report therefore follows the 48×36 inch landscape format of the
existing CFD poster in the portfolio repo. **Confirm the actual symposium size
and any required template before printing.**

---

## 6. Concrete next steps, in priority order

**Done since this report was first written (2026-11-23):**

- ~~Retrain the locked GINE across multiple seeds~~ — done, and it found more
  than expected: see §4. The protocol is non-reproducible on MPS.
- ~~Rewrite `publication_key_scientific_findings.csv`~~ — done.
- ~~Freeze `requirements.txt`~~ — done, with a determinism warning at the top.

**Still to do before the poster is printed:**

1. **Confirm the symposium's required poster size and template.** Nothing of
   the kind exists on this Mac; the draft uses 48 × 36 in to match the CFD
   poster.
2. **Clear and re-run notebooks 05 and 14** top to bottom so no stale error
   outputs remain, and switch notebook 14's GINE device to CPU so the locked
   numbers it prints are reproducible.

**Before the manuscript:**

3. Write `README.md` — question, dataset, pipeline, how to reproduce, results
   summary, limitations.
4. Write `paper/03_results.md` directly from the results tables, then
   `01_introduction.md`, `04_discussion.md`, `05_limitations.md`.
5. Populate `references/` with the literature matrix (ClinTox/MoleculeNet,
   scaffold splitting, AUPRC under imbalance, benchmark label quality,
   GNN reproducibility/variance).
6. Consider adding a second graph architecture or a pretrained molecular model
   only after the determinism fix, and report seed distributions for it.
7. Report an operating-point analysis (sensitivity at a fixed, pre-specified
   false-positive rate) rather than only threshold-free AUROC/AUPRC.

**Explicitly not needed:** more classical models. Three is enough and the brief
already decided this.

---

## 7. A note on protein structures / AlphaFold

The project has **no protein targets**. ClinTox CT_TOX is a ligand-only,
phenotypic endpoint — clinical trial toxicity outcomes attached to SMILES
strings. There are no target annotations, no sequences, no docking, no
structural work anywhere in the pipeline; a search of all notebooks, tables and
drafts returned zero mentions of proteins, UniProt, PDB or AlphaFold.

Adding AlphaFold structure images to this poster would therefore be decoration
that implies a structural component the study does not have. On a poster whose
main asset is its evaluation honesty, in front of reviewers who will know
ClinTox is ligand-based, that is a net negative. It is the kind of thing that
loses credibility rather than gaining visual impact.

A **"Proposed extension" panel has been added** to the poster on this basis,
with your approval. It shows hERG (KCNH2), the canonical clinical
cardiotoxicity liability protein, and is captioned as a proposed
structure-aware extension — explicitly not a result of this study.

The structure shown is **experimental, not predicted**: RCSB PDB 5VA2, cryo-EM
at 3.8 Å (Wang W. & MacKinnon R., *Cell* 2017;169:422). AlphaFold would have
been the wrong source here precisely because an experimental structure exists;
the panel's caption notes that AlphaFold DB predictions would be used, and
labelled as predicted, only for targets lacking one. The figure is rendered
from the deposited biological assembly by `poster/render_herg.py` as a
Cα trace: four subunits coloured separately, with the K+ selectivity filter
(S624–G628) marked.

Files downloaded (RCSB only, into an isolated scratch directory):
`5VA2.cif`, `5VA2-assembly1.cif`, and the entry metadata JSON. The rendered
figure is saved as `figures/herg_5va2_structure.png`.

This remains cosmetic rather than scientific. If a reviewer asks what the
protein has to do with the models, the honest answer — which the caption
already gives — is: nothing yet, that is the proposal.
