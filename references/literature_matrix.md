# Literature matrix

Maps every `[citation needed]` placeholder in the manuscript to a candidate
reference.

---

## How to read this file, and its limits

**Bibliographic metadata was verified** on 2026-11-23 by querying the Crossref
REST API (journal articles) and the arXiv API (conference and preprint
versions) by title, and recording the returned authors, venue, year, volume,
pages and identifier. The "Checked" column states which. Entries marked
`UNVERIFIED` could not be confirmed this way and must be looked up by hand.

**The content of these papers has not been verified.** Metadata matching tells
you a paper exists with that title; it does not tell you the paper supports the
claim it is attached to here. Candidates were selected from recall of the
field, which is exactly the kind of source the collaborator brief warns against
relying on.

**Before citing any entry below, read it.** Confirm it supports the specific
sentence it is attached to, and add it to Zotero from the publisher record
rather than from this file. Entries that do not survive that check should be
removed, not reworded.

Conference papers are listed with their arXiv record where that is what was
verifiable. The canonical citation for several of these is the conference
proceedings (ICLR, JMLR), which should be used in the final reference list.

---

## Matrix

| # | Placeholder | Section | Candidate | Checked |
|---|---|---|---|---|
| 1 | clinical attrition and its causes | Intro 1.1 | Waring 2015; Harrison 2016 | Crossref |
| 2 | in silico toxicity prediction | Intro 1.1 | Raies & Bajic 2016 | Crossref |
| 3 | MoleculeNet; molecular representation learning | Intro 1.2 | Wu 2018; Rogers & Hahn 2010 | Crossref |
| 4 | analogue bias in molecular benchmarks | Intro 1.3 | Wallach & Heifets 2018; Sheridan 2013 | Crossref |
| 5 | Bemis-Murcko scaffolds; scaffold split practice | Intro 1.3 | Bemis & Murcko 1996; Wu 2018 | Crossref |
| 6 | AUROC versus AUPRC under class imbalance | Intro 1.4, Disc 4.3 | Davis & Goadrich 2006; Saito & Rehmsmeier 2015 | Crossref |
| 7 | data quality in molecular benchmarks | Intro 1.5 | Fourches 2010 | Crossref |
| 8 | variance in GNN molecular property prediction | Intro 1.6, Disc 4.6 | Errica 2019; Shchur 2018 | arXiv |
| 9 | ClinTox construction; benchmark data quality | Disc 4.2 | Gayvert 2016; Fourches 2010 | Crossref |
| 10 | MoleculeNet; Bemis-Murcko; scaffold split practice | Disc 4.9 | Wu 2018; Bemis & Murcko 1996 | Crossref |
| 11 | ClinTox citation | Methods, 2 places | Gayvert 2016; Wu 2018 | Crossref |

**Software and guidance**, cited in Methods rather than as claims: Chen &
Guestrin 2016 (XGBoost); Pedregosa 2012 (scikit-learn); Fey & Lenssen 2019
(PyTorch Geometric); Xu 2018 and Hu 2019 (GIN / GINE); Landrum (RDKit); OECD
2007; Collins 2024 (TRIPOD+AI); Moons 2025 (PROBAST+AI).

---

## References

### Dataset and benchmark

**Wu, Z., Ramsundar, B., Feinberg, E.N., Gomes, J., Geniesse, C., Pappu, A.S.,
Leswing, K., Pande, V.** (2018) MoleculeNet: a benchmark for molecular machine
learning. *Chemical Science* 9, 513-530. doi:10.1039/c7sc02664a
*Crossref-verified. Source of the ClinTox benchmark as distributed.*

**Gayvert, K.M., Madhukar, N.S., Elemento, O.** (2016) A Data-Driven Approach
to Predicting Successes and Failures of Clinical Trials. *Cell Chemical
Biology* 23, 1294-1301. doi:10.1016/j.chembiol.2016.07.023
*Crossref-verified. Believed to be the primary source of the ClinTox
clinical-trial outcome labels — confirm this before citing it as such, since
the provenance chain from this paper into MoleculeNet has not been checked.*

### Molecular representation

**Rogers, D., Hahn, M.** (2010) Extended-Connectivity Fingerprints. *Journal of
Chemical Information and Modeling* 50, 742-754. doi:10.1021/ci100050t
*Crossref-verified. The ECFP/Morgan fingerprint used here.*

**Bemis, G.W., Murcko, M.A.** (1996) The Properties of Known Drugs. 1.
Molecular Frameworks. *Journal of Medicinal Chemistry* 39, 2887-2893.
doi:10.1021/jm9602928
*Crossref-verified. Origin of the scaffold definition used for grouping.*

### Evaluation design and benchmark bias

**Wallach, I., Heifets, A.** (2018) Most Ligand-Based Classification Benchmarks
Reward Memorization Rather than Generalization. *Journal of Chemical
Information and Modeling* 58, 916-932. doi:10.1021/acs.jcim.7b00403
*Crossref-verified. Directly relevant to the analogue-bias argument in
Introduction 1.3.*

**Sheridan, R.P.** (2013) Time-Split Cross-Validation as a Method for
Estimating the Goodness of Prospective Prediction. *Journal of Chemical
Information and Modeling* 53, 783-790. doi:10.1021/ci400084k
*Crossref-verified. Argues the same point for temporal rather than scaffold
splitting; cite as a parallel case, not as support for scaffold splitting
specifically.*

### Metrics under class imbalance

**Davis, J., Goadrich, M.** (2006) The relationship between Precision-Recall
and ROC curves. *Proceedings of the 23rd International Conference on Machine
Learning (ICML '06)*, 233-240. doi:10.1145/1143844.1143874
*Crossref-verified.*

**Saito, T., Rehmsmeier, M.** (2015) The Precision-Recall Plot Is More
Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced
Datasets. *PLOS ONE* 10, e0118432. doi:10.1371/journal.pone.0118432
*Crossref-verified. The closest match to the claim made in Discussion 4.3.*

### Data curation

**Fourches, D., Muratov, E., Tropsha, A.** (2010) Trust, But Verify: On the
Importance of Chemical Structure Curation in Cheminformatics and QSAR Modeling
Research. *Journal of Chemical Information and Modeling* 50, 1189-1204.
doi:10.1021/ci100176x
*Crossref-verified. The standard reference for the curation argument in
Discussion 4.2.*

### Graph neural networks, variance and reproducibility

**Errica, F., Podda, M., Bacciu, D., Micheli, A.** (2019) A Fair Comparison of
Graph Neural Networks for Graph Classification. arXiv:1912.09893.
*arXiv-verified. Published at ICLR 2020 — use the proceedings citation in the
final reference list.*

**Shchur, O., Mumme, M., Bojchevski, A., Günnemann, S.** (2018) Pitfalls of
Graph Neural Network Evaluation. arXiv:1811.05868.
*arXiv-verified. Relevant to the variance argument in Discussion 4.6.*

**Xu, K., Hu, W., Leskovec, J., Jegelka, S.** (2018) How Powerful are Graph
Neural Networks? arXiv:1810.00826.
*arXiv-verified. Published at ICLR 2019. Source of the GIN architecture.*

**Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., Leskovec, J.**
(2019) Strategies for Pre-training Graph Neural Networks. arXiv:1905.12265.
*arXiv-verified. Published at ICLR 2020. Believed to be the source of the GINE
edge-feature variant used here — confirm before citing it for that specific
purpose.*

### Attrition and in silico toxicology

**Waring, M.J., et al.** (2015) An analysis of the attrition of drug candidates
from four major pharmaceutical companies. *Nature Reviews Drug Discovery* 14,
475-486. doi:10.1038/nrd4609
*Crossref-verified. Full author list not recorded here; take it from the
publisher record.*

**Harrison, R.K.** (2016) Phase II and phase III failures: 2013-2015. *Nature
Reviews Drug Discovery* 15, 817-818. doi:10.1038/nrd.2016.184
*Crossref-verified.*

**Raies, A.B., Bajic, V.B.** (2016) In silico toxicology: computational methods
for the prediction of chemical toxicity. *WIREs Computational Molecular
Science* 6, 147-172. doi:10.1002/wcms.1240
*Crossref-verified.*

### Reporting guidance

**Collins, G.S., et al.** (2024) TRIPOD+AI statement: updated guidance for
reporting clinical prediction models that use regression or machine learning
methods. *BMJ* 385, q902. doi:10.1136/bmj.q902
*Title, venue, year, page and DOI verified against the registrar record.
**The author list and volume are absent from that record**, so "Collins, G.S.,
et al." here is from recall — confirm it against the published paper before
citing.*

**Moons, K.G.M., et al.** (2025) PROBAST+AI: an updated quality, risk of bias,
and applicability assessment tool for prediction models using regression or
artificial intelligence methods. *BMJ* 388, e082505.
doi:10.1136/bmj-2024-082505
*Crossref-verified. Full author list not recorded here.*

**OECD** (2007) Guidance Document on the Validation of (Quantitative)
Structure-Activity Relationship [(Q)SAR] Models. OECD Series on Testing and
Assessment, No. 69.
*UNVERIFIED — not retrievable through Crossref. Confirm the series number, year
and title against the OECD publications site before citing.*

### Software

**Chen, T., Guestrin, C.** (2016) XGBoost: A Scalable Tree Boosting System.
*Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining*, 785-794. doi:10.1145/2939672.2939785
*Crossref-verified.*

**Pedregosa, F., et al.** (2012) Scikit-learn: Machine Learning in Python.
arXiv:1201.0490.
*arXiv-verified (19 authors). The canonical citation is Journal of Machine
Learning Research 12, 2825-2830 (2011) — use that, and confirm the page range.*

**Fey, M., Lenssen, J.E.** (2019) Fast Graph Representation Learning with
PyTorch Geometric. arXiv:1903.02428.
*arXiv-verified. Presented at the ICLR 2019 Workshop on Representation Learning
on Graphs and Manifolds.*

**Landrum, G., et al.** RDKit: Open-source cheminformatics.
*UNVERIFIED — software, no DOI retrieved. Cite the version recorded in
`requirements.txt` (rdkit 2026.3.6) and the project URL.*

### Structure shown in presentation materials

**Wang, W., MacKinnon, R.** (2017) Cryo-EM Structure of the Open Human
Ether-à-go-go-Related K+ Channel hERG. *Cell* 169, 422-430.e10.
doi:10.1016/j.cell.2017.03.048
*Crossref-verified. RCSB PDB entry 5VA2. Experimental structure, not predicted,
and not a result of this study. Cited only for the proposed-extension panel on
the poster.*

---

## Gaps

No candidate was identified for these, and they may need either a source or
rewording:

- A reference for MPS or GPU backend non-determinism specifically. Discussion
  4.6 currently rests on this study's own measurements, which is defensible,
  but a pointer to the PyTorch reproducibility documentation would strengthen
  it. That documentation is a URL, not a citable paper.
- A reference for the claim that curation decisions are "rarely reported in
  enough detail to reconstruct" (Discussion 4.8, recommendation 2). This is
  currently an assertion. Either find a study that surveys reporting practice,
  or soften it to describe what was observed here.
