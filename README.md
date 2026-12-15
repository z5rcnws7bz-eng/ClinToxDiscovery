# Does molecular machine learning generalize to new chemistry?

A locked-protocol benchmark of clinical toxicity prediction on ClinTox.

**Research author and project lead:** Jace E. Roman, Temple University ([jace.roman@temple.edu](mailto:jace.roman@temple.edu))

[Read the research manuscript (PDF)](paper/ClinTox_Reliability_Manuscript.pdf)

Research page: [qevora.dev/drug-discovery](https://qevora.dev/drug-discovery/)

---

## The question

Most molecular machine-learning results are reported on randomly split data.
Random splitting can place close analogues of the same chemical series in both
the training and the evaluation set, so a model can score well by recognising
chemistry it has already seen. Drug discovery asks the opposite question: how
does a model behave on a scaffold nobody has tested yet?

This study measures that gap directly, under a protocol fixed before any
held-out data were examined, on the ClinTox CT_TOX endpoint.

**It predicts a benchmark endpoint. It does not predict whether a drug is
safe.** No external, prospective or experimental validation has been performed.

---

## What the study found

**Data curation mattered more than model architecture.** An audit found 19
duplicated canonical structures in ClinTox, every one of which carried
contradictory toxicity labels. Removing the 38 affected records raised mean
AUPRC by 0.081 under random validation and 0.035 under scaffold validation —
more than the gap between any two model families tested.

**Stereochemistry mattered most where chemistry was least familiar.**
Chirality-aware fingerprints improved AUPRC by 0.018 under random validation
and 0.036 under scaffold validation, roughly twice as much.

**The metric, not the model, decided whether a generalization gap was
visible.** Across logistic regression, random forest and XGBoost, AUROC moved
by at most 0.007 between random and scaffold validation — once in favour of the
harder split — while AUPRC fell every time. On an endpoint with 6.45%
prevalence, reporting AUROC alone would have hidden the effect entirely.

**On the locked held-out partitions**, chirality-aware XGBoost reached AUPRC
0.523 (random) and 0.392 (scaffold), 7.6 and 5.6 times the base rate. Useful
for triage; nowhere near sufficient for a safety decision. At the operating
threshold the model still misses half the toxic compounds (sensitivity
0.40–0.50, specificity ~0.96).

**The graph neural network's locked result did not replicate.** See below. This
is a finding of the project, not a footnote to it.

---

## The replication failure, stated plainly

The locked GINE result originally reported (random AUPRC 0.064, scaffold 0.150)
is not reproducible. Rerunning the identical protocol — same frozen partitions,
same architecture, same hyperparameters, same fixed epoch counts — and varying
only the seed gives, over 21 runs on CPU:

| Partition | Originally reported | Rerun mean (SD) | Range |
|---|---|---|---|
| Random | 0.064 | 0.365 (0.135) | 0.140–0.632 |
| Scaffold | 0.150 | 0.267 (0.110) | 0.097–0.479 |

The cause is the compute backend, not the seed. This pipeline is
bit-reproducible on CPU. On the PyTorch MPS backend, which the original run
used, it is not: holding the seed fixed at 42, ten repeats spanned AUPRC
0.070–0.592 on the random partition.

Consequences:

- The claim that fingerprints outperform graph networks on this benchmark is
  **withdrawn**. XGBoost leads on point estimates, but with this much training
  variance and ten positives per partition the ordering is not established.
- The locked GINE result is now reported as a mean and spread over seeds, never
  as a single run.
- **Every classical result is unaffected.** Logistic regression, random forest
  and XGBoost are deterministic here and reproduce exactly.
- The original outputs are preserved unchanged in
  `results/archive_original_mps_run/` as the provenance record.

Reproduce it with `src/multiseed_gine_locked.py`. Full account in
`PROJECT_STATUS.md` section 4 and `research_log.md`.

---

## Data

ClinTox, as distributed with MoleculeNet / DeepChem. Endpoint `CT_TOX`, a
binary clinical-trial toxicity label. `FDA_APPROVED` is retained for
descriptive and error analysis but is not the prediction target.

ClinTox is ligand-only: SMILES strings and labels. There are no protein
targets, no structures and no docking anywhere in this study.

| File | Rows | What it is |
|---|---|---|
| `data/raw/clintox.csv` | 1,484 | As downloaded, unmodified |
| `data/processed/clintox_benchmark_faithful.csv` | 1,480 | RDKit-valid only; retains conflicting duplicates for benchmark comparability |
| `data/processed/clintox_structure_consistent.csv` | 1,442 | **Primary analysis set.** Removes all 38 records in the 19 contradictory duplicate groups. 93 positive (6.45%) |

Audit findings: 4 records invalid under RDKit; 19 duplicated canonical
structures, all 19 with conflicting labels; 783 unique Bemis-Murcko scaffolds,
600 of them singletons (76.6%); 129 acyclic molecules; 14 multi-fragment
records, all CT_TOX-positive and retained deliberately rather than stripped to
a largest fragment.

---

## Method, in brief

- **Representations.** 2,048-bit Morgan fingerprints, radius 2, chirality-aware;
  molecular graphs (10 node features, 6 edge features) for the GNN.
- **Models.** Logistic regression, random forest, XGBoost, GINE graph neural
  network.
- **Validation.** Repeated stratified random cross-validation and repeated
  Bemis-Murcko scaffold-grouped cross-validation, 5 folds by 10 seeds = 50
  evaluations per model; nested cross-validation for the GNN. Acyclic molecules
  each receive a unique group ID rather than being pooled into one artificial
  scaffold family.
- **Locked test.** Partitions frozen before model development, never used for
  selection or tuning, evaluated once.
- **Metrics.** AUROC and AUPRC, with AUPRC emphasised given the imbalance; plus
  calibration (Brier skill score), bootstrap intervals, and for the GNN the
  across-seed spread.

Reporting follows OECD (Q)SAR validation principles, TRIPOD+AI and PROBAST+AI
as methodological guides.

---

## Layout

```
data/raw, data/processed    datasets, before and after curation
notebooks/                  01-15, the analysis pipeline, run in order
src/                        standalone scripts (multi-seed GNN reruns)
results/                    result tables and locked split assignments
results/archive_original_mps_run/   superseded outputs, kept for provenance
figures/                    study figures
poster/                     poster PDF and the script that builds it
references/                 bibliography and literature notes
PROJECT_STATUS.md           historical project audit
research_log.md             dated decision record
```

Notebooks run in numerical order: audit, standardization, features, the four
model families, similarity, calibration, error analysis, sensitivity analyses,
the locked test, then synthesis.

---

## Reproducing

Python 3.11.16, macOS arm64. Versions pinned in `requirements.txt`.

```bash
conda create -n clintox python=3.11
conda activate clintox
pip install -r requirements.txt
python -m ipykernel install --user --name clintox
```

Then run `notebooks/01` through `notebooks/15` in order, selecting the
`clintox` kernel.

The multi-seed GNN analysis is a standalone script:

```bash
python src/multiseed_gine_locked.py --seeds 20 --device cpu
```

**Run GNN work on CPU.** The MPS backend is not deterministic for this model
and will not reproduce these numbers — that is itself one of the findings.

The poster rebuilds from the result tables, so its numbers cannot drift from
the analysis:

```bash
python poster/build_poster.py
```

---

## Status

Complete: the data audit, the full modelling pipeline, all four architectures,
repeated and nested validation, similarity, calibration, error and sensitivity
analyses, the locked held-out evaluation, the multi-seed reproducibility
analysis, and the symposium poster.

Symposium poster dimensions are an assumption (48 x 36 inches landscape,
inherited from a previous poster) and have not been confirmed against the
symposium's requirements.

---

## Limitations

One small retrospective public benchmark with demonstrably noisy labels. Ten
positive molecules in each locked test partition, so every interval is wide and
no two locked-test numbers can be confidently ranked. Sensitivity of 0.40–0.50
at the operating threshold. No external dataset, no prospective validation, no
wet-lab validation. Results characterise the ClinTox CT_TOX endpoint and
support no claim about clinical drug safety.

---

## References

Dataset: ClinTox, distributed with MoleculeNet (Wu et al., *Chemical Science*,
2018) and DeepChem.

Software: RDKit, scikit-learn, XGBoost, PyTorch, PyTorch Geometric, matplotlib.

Structure shown in the poster's proposed-extension panel: RCSB PDB 5VA2, hERG
cryo-EM structure, Wang W. & MacKinnon R., *Cell* 2017;169:422. Experimental,
not predicted, and not a result of this study.
