# Research log — decision record

A dated record of decisions that are not recoverable from the code or the
results tables: protocol changes, claims withdrawn, and choices made about how
the work is presented. The collaborator brief asks for this for any change to
preprocessing, exclusions, hyperparameters or sensitivity analyses.

Entries are append-only. Do not edit a past entry; add a new one that
supersedes it.

---

## 2026-11-23 — Locked GINE evaluation: protocol changed, claim withdrawn

**What was found.** The locked held-out GINE result reported in notebook 14
(random AUPRC 0.064, scaffold 0.150) does not replicate. Rerunning the
identical protocol — same frozen partitions, same architecture, same
hyperparameters, same fixed epoch counts (37 random, 26 scaffold) — and varying
only the seed gives, over 21 runs on CPU:

| Partition | Reported | Rerun mean (SD) | Range | Runs at or below reported |
|---|---|---|---|---|
| Random | 0.064 | 0.365 (0.135) | 0.140–0.632 | 0 / 21 |
| Scaffold | 0.150 | 0.267 (0.110) | 0.097–0.479 | 4 / 21 |

**Cause.** The compute backend, not the seed. Notebook 14 selected
`mps` when available. CPU is bit-reproducible for this pipeline; MPS is not.
Holding the seed fixed at 42, ten repeats on MPS spanned AUPRC 0.070–0.592
(random) and 0.121–0.544 (scaffold). The first MPS run in a fresh process
returned AUROC 0.457 / AUPRC 0.070 — close to the originally reported
0.449 / 0.064 — and ran roughly twice as slow as subsequent runs, which is
consistent with first-call compilation. That mechanism is *not* claimed as
established; what is established is that seeding does not pin this model on
MPS.

**Protocol changes made.**
1. Notebook 14 now forces `device = torch.device("cpu")` for the locked GINE
   evaluation.
2. The locked GINE result is reported as a mean and spread over 21 seeds, not
   as a single run. The seed-42 run is retained for the saved per-molecule
   predictions and remains inspectable.
3. In `publication_master_locked_test_table.csv` and the locked-test figure,
   GINE uncertainty is the observed seed range; XGBoost keeps its stratified
   test-set bootstrap. An `Uncertainty_basis` column records which is which.

**Claim withdrawn.** That fingerprints outperform graph networks on this
benchmark. XGBoost still leads on point estimates (0.523 / 0.392 against rerun
means 0.365 / 0.267), but with this much training variance and ten positives
per partition the ordering is not established. The paired bootstrap previously
used to support it resamples the test set only and cannot capture training
variance; it is retained in notebook 14 for continuity with a caveat cell
attached.

**Unaffected.** All classical results. Logistic regression, random forest and
XGBoost are deterministic here and reproduce exactly; the XGBoost locked values
after the CPU re-run are bit-identical to the originals.

**Provenance.** The original MPS-era outputs are preserved unchanged in
`results/archive_original_mps_run/` with a README. They are the record of what
was first reported and should not be deleted.

**Note for the manuscript.** The original run was not merely unlucky. It was
trained once, at a fixed epoch count, with no validation set, no early stopping
and no replication check, on a non-deterministic backend. Any one of those
guards would have caught it. That is the methodological point worth making.

**Artefacts.** `src/multiseed_gine_locked.py`,
`results/gine_locked_multiseed_{runs,summary}.csv`,
`results/gine_locked_multiseed_{runs,summary}_mps_fixedseed.csv`,
`results/locked_gine_seed_scores.csv`,
`figures/gine_locked_seed_variance.png`.

---

## 2026-11-23 — Environment pinned

`requirements.txt` was empty; the versions that produced the results were
unrecorded. Now pinned (Python 3.11.16, macOS arm64, conda env `clintox`), with
a determinism warning at the top directing GNN reruns to CPU.

---

## 2026-11-23 — Symposium abstract framing

**Decision: lead on the generalization question.** The replication failure
stays as the closing result in all three length variants rather than becoming
the headline.

**Reasoning.** The study was designed around the generalization question and
the locked protocol was built to test scaffold-versus-random evaluation.
Reframing the abstract around a finding discovered during an audit would
misrepresent what the work set out to do.

**Considered and rejected:** a replication-led framing. The argument for it is
that scaffold splits being harder than random splits is already established in
the literature, whereas a pre-registered result caught failing to replicate is
less common. Heard and not taken.

**Artefact.** `paper/symposium_abstract.md` — three lengths (299 / 250 / 150
words), each number traced to its source table.

---

## 2026-11-23 — Paired model comparison reverses after the backend fix

Recorded because the change is material and easy to miss. The paired bootstrap
of XGBoost minus GINE on the locked partitions, recomputed with the
deterministic CPU predictions, no longer supports the original conclusion.

| Partition | Metric | Original (MPS) | 95% CI | Current (CPU) | 95% CI |
|---|---|---|---|---|---|
| Random | AUROC | +0.346 | 0.147 to 0.516 | -0.110 | -0.328 to 0.051 |
| Random | AUPRC | +0.457 | 0.180 to 0.709 | -0.118 | -0.387 to 0.117 |
| Scaffold | AUROC | +0.138 | 0.012 to 0.270 | +0.102 | -0.019 to 0.221 |
| Scaffold | AUPRC | +0.271 | 0.026 to 0.560 | +0.140 | -0.237 to 0.520 |

Originally all four intervals excluded zero and favoured XGBoost. All four now
include zero, and on the random partition the point estimate favours GINE. The
apparent superiority of fingerprints over graph representations was an artefact
of the single collapsed GINE run.

This does not mean the comparison now favours GINE. It means the comparison is
uninformative at this sample size, which is what section 3.10 of the Results
states. The interval still does not capture training-run variance, so even
these wider intervals are optimistic.

---

## 2026-11-23 — Version control initialised

`git init` run after the analysis was complete, so the repository opens with a
single snapshot commit and no prior history. Author identity mirrors the
GitHub noreply address already used in the author's other repositories. No
remote is configured and nothing has been pushed.

The commit message records what in the tree is prior work and what was added
on 2026-11-23, since the commit graph cannot distinguish them.

---

## 2026-11-23 — Target journal confirmed: Journal of Cheminformatics

**Confirmed by the author.** The faculty-mentor discussion the brief calls for
has still not happened, and the author list remains unsettled; neither blocks
drafting, but both block submission. The collaborator brief assigns the target-journal
shortlist to a discussion with the faculty mentor; this is a starting point.

Candidates checked for available submission templates: Journal of Chemical
Information and Modeling, Journal of Cheminformatics, Digital Discovery,
Molecular Informatics, Chemical Science, Scientific Reports, PLOS ONE, Machine
Learning: Science and Technology, Patterns, Artificial Intelligence in the Life
Sciences, Briefings in Bioinformatics, Nature Machine Intelligence. All exist.

Chose Journal of Cheminformatics on scope: it publishes benchmarking,
methodology and reproducibility work in cheminformatics, which is what this is.
Three of the study's own key references (Fourches 2010, Sheridan 2013, Wallach
and Heifets 2018) sit in the adjacent JCIM literature, so the audience is
right either way.

Verified against the journal's own guidelines on 2026-11-23:

- **Scope fits.** The journal covers "all aspects of cheminformatics… QSAR, and
  data mining techniques".
- **APC £1,690 / $2,390 / €1,990 plus tax**, set at the date of acceptance.
  This is a real obstacle for an unfunded undergraduate project. Springer
  Nature institutional agreements and waivers exist — check Temple's status
  before committing. JCIM remains the subscription alternative with no
  mandatory APC.
- The journal has migrated from BioMed Central to Springer Nature Link. Old
  `jcheminf.biomedcentral.com` guideline URLs redirect to the journal home.

**Could not verify:** the article-type page carrying the 350-word abstract
limit, the "Scientific Contribution" requirement, the keyword range and the
reference style is not reachable from the migrated guidelines. Those four
items are still third-party claims and are marked as such in
`paper/front_matter.md`. Settle them by reading a recent article in the journal
or asking the editorial office.

Front matter written to the journal's spec in `paper/front_matter.md`;
`paper/build_manuscript.py` assembles the sections in the journal's order and
enforces the abstract, Scientific Contribution, keyword and declaration rules.

`paper/build_manuscript.py` enforces the abstract, Scientific Contribution,
keyword and declaration rules at build time, so if any of the unverified
limits turns out to differ, changing the constant at the top of that script
re-checks the whole manuscript.

---

## 2026-11-23 — Venue options checked; symposium window opens in December

Checked candidate venues against their own sites rather than directories.
Written up in `paper/submission_targets.md`.

**Temple Symposium for Undergraduate Research and Creativity 2027** is the
poster's real target: event 8 April 2027, applications open **early December
2026**, deadline early February 2027. The 2026 round closed on 2 February 2026
and was held 26 March 2026, so this is the next cycle. Requires faculty
endorsement rendered in the Symposium portal.

**AJUR (American Journal of Undergraduate Research)** is the best journal fit:
active (Volume 23 Issue 3, September 2026), quarterly since 2002, no fees, no
deadlines, no word limit, with subject editors for computer science and
computational chemistry. Two hard gates: a mentor approval form submitted from
an institutional email, and seven nominated reviewers who are not associates.
Its format is single-spaced single-column with superscript numbered
references, so the double-spaced Maneto package does not transfer directly.

**Maneto** should not be used until someone confirms it still exists.

**The binding constraint across every option is the missing faculty mentor.**
The symposium will not accept an unendorsed abstract, AJUR will not open an
unapproved submission, and JYI requires a supervisor with a doctorate. This has
been an open item since the audit began and is now the single thing gating
publication.

A preprint is the only route with no gatekeeper, and would also supply the
citable DOI that the data-availability statement currently lacks.

---

## 2026-11-23 — AJUR version built; first person removed from the manuscript

`paper/build_ajur.py` builds `paper/ajur/` to AJUR's published style:
Garamond, 16 pt title and 10 pt body, 1 inch top and bottom margins with 0.75
inch sides, single-spaced, no page numbering, and AJUR's obligatory STEM
section order.

Three sections AJUR requires were written for it and did not previously exist:
CONCLUSIONS, ABOUT STUDENT AUTHOR and PRESS SUMMARY. Limitations folded into
DISCUSSION, since AJUR has no separate Limitations section.

**Prose change applied to the shared section files:** AJUR forbids I and
we anywhere in the text. Ten first-person sentences in Methods and
Discussion were rewritten impersonally. This changes the Journal of
Cheminformatics version too, which is harmless — impersonal phrasing is
conventional there as well — but it is a change to the manuscript's voice and
is recorded here rather than left implicit.

Outstanding for AJUR specifically: the mentor approval form, seven nominated
reviewers, the numbered reference list, five [TO COMPLETE] markers, roughly 49
numbers under ten that AJUR would spell out, and embedded figures.

---

## Open items

- **Symposium requirements are unknown.** Poster dimensions, template, abstract
  word limit, submission format and deadline have not been confirmed. The
  poster currently uses 48 x 36 in landscape, inherited from the CFD poster in
  the portfolio repository. This is an assumption, not a requirement.
- **Author list undecided.** The collaborator brief describes this as
  faculty-mentored work, but no mentor is named in the project. Whether anyone
  else belongs on the abstract or poster has not been settled.
- **Notebook 05** still contains one stale `NameError` output from a QC cell
  run before its dependency. Deterministic and harmless; one clean re-run
  clears it.
- **References are the binding gap.** The manuscript is drafted in full, but
  the Introduction and Discussion carry 8 and 5 `[citation needed]`
  placeholders respectively. `references/` is empty. Nothing is submittable
  until these are supplied from primary sources rather than from summaries.
- **The reproducibility analysis was not pre-specified.** It is flagged as a
  post-hoc addition in Introduction section 1.7 and reported as such in Results
  3.9 and Discussion 4.6. That framing should survive editing; it is the
  difference between an honest unplanned finding and an implied prediction.
