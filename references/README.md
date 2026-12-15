# References

## Files

| File | What it is |
|---|---|
| `clintox_references.ris` | 22 records, RIS format. **Use this for Zotero.** |
| `clintox_references.bib` | The same 22 records, BibTeX. |
| `literature_matrix.md` | Maps each manuscript citation placeholder to a reference, with notes |

## Importing into Zotero

Zotero is not installed on this machine, so the records could not be added to a
library directly. To import:

1. Zotero → File → Import…
2. Choose **A file (BibTeX, RIS, Zotero RDF, etc.)**
3. Select `clintox_references.ris`
4. Tick **Place imported collections and items into new collection** so these
   land in their own collection rather than loose in your library

RIS is preferred over BibTeX here because Zotero's RIS reader handles the
publisher-supplied fields more cleanly.

## Where these records came from

**Fetched from the registrar, not transcribed.** Each of the 16 journal and
conference records was retrieved on 2026-11-23 by content negotiation against
`https://doi.org/<DOI>`, which returns the record held by the DOI registration
agency (Crossref for all of these). The 6 preprint records were retrieved from
the arXiv API by identifier. No bibliographic field in these files was typed
from memory.

This matters because the alternative — an assistant writing out citations from
recall — produces entries that look correct and contain plausible, wrong page
numbers and years. These do not have that failure mode. What they can still be
is *the wrong paper for the claim*; see below.

## What is still unverified

**The content of these papers has not been checked against the claims they are
attached to.** Metadata retrieval confirms a paper exists with that title, DOI
and author list. It does not confirm the paper supports the sentence it is
cited for in the manuscript. The candidate list was assembled from recall of
the field, which is exactly the kind of source to be sceptical of.

Read each paper before citing it. Two entries in particular are flagged in
`literature_matrix.md` as uses I am not confident about:

- **Gayvert et al. 2016** as the provenance of the ClinTox labels — the chain
  from that paper into MoleculeNet has not been traced.
- **Hu et al. 2019** as the source of the GINE edge-feature variant — plausible
  but unconfirmed.

## Known defects in the publisher records

**TRIPOD+AI (`10.1136/bmj.q902`) — the registrar record has no authors.** It
carries the DOI, title, journal, year and page, but **no author list and no
volume**. This is a defect in the record BMJ deposited, not a retrieval
failure. (The BibTeX rendering of the same record drops the title as well; the
RIS keeps it, which is one reason to import the RIS.) Add the authors from the
published paper before citing it, and do not accept an author list from any
automated source, including this project's `literature_matrix.md`, where it is
given from recall and marked as such.

**Raies & Bajic (`10.1002/wcms.1240`)** — the publisher's own title field
contains HTML markup (`<i>In silico</i>`). Clean it after import.

**Not included, and must be added by hand:**

- OECD (2007) *Guidance Document on the Validation of (Quantitative)
  Structure-Activity Relationship [(Q)SAR] Models*, OECD Series on Testing and
  Assessment No. 69. Not retrievable through Crossref; confirm series number
  and year against the OECD publications site.
- RDKit. Software with no retrieved DOI. Cite the version pinned in
  `requirements.txt` (2026.3.6) and the project URL.

## Claims with no candidate reference

Two statements in the manuscript are currently unsupported and need either a
source or rewording. Both are listed at the end of `literature_matrix.md`:

1. GPU backend non-determinism (Discussion 4.6) rests on this study's own
   measurements. Defensible, but a pointer to the PyTorch reproducibility
   documentation would strengthen it.
2. The claim that curation decisions are "rarely reported in enough detail to
   reconstruct" (Discussion 4.8) is an assertion. Either find a study surveying
   reporting practice, or narrow it to what was observed here.
