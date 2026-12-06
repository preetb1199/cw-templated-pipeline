# Publications, Citation & Attribution

## 1. Primary Peer-Reviewed Publication

- **Title:** *Monitoring of continuous-wave hardware injections in LIGO interferometers during the O4 observing run*
- **Authors:** Preet Baxi ([ORCID: 0009-0007-3653-9808](https://orcid.org/0009-0007-3653-9808))¹, Jessica Leviton¹,⁵, Eilam Morag²,⁶, Matthew Pitkin ([ORCID: 0000-0003-4548-526X](https://orcid.org/0000-0003-4548-526X))³,⁴, and Keith Riles ([ORCID: 0000-0002-6418-5812](https://orcid.org/0000-0002-6418-5812))¹
  - ¹ Department of Physics, University of Michigan, Ann Arbor, MI, USA
  - ² Department of Electrical and Computer Engineering, University of Michigan, Ann Arbor, MI, USA
  - ³ CEDAR Audio Ltd, Cambridge, UK
  - ⁴ School of Physics & Astronomy, University of Glasgow, Glasgow, UK
  - ⁵ Now at Aysling Corporation, Ann Arbor, MI, USA
  - ⁶ Now at Department of Electrical & Computer Engineering, University of California, Los Angeles, CA, USA
- **Journal:** *Classical and Quantum Gravity*, Volume **43**, Issue **13**, Article **135019** (2026)
- **Publisher:** IOP Publishing Ltd
- **DOI:** [https://doi.org/10.1088/1361-6382/ae7adb](https://doi.org/10.1088/1361-6382/ae7adb)
- **arXiv Preprint:** [https://arxiv.org/abs/2601.09918](https://arxiv.org/abs/2601.09918) (`astro-ph.IM`, `gr-qc`)
- **Publication Timeline:**
  - Preprint posted (`arXiv:2601.09918v1`): 14 January 2026
  - Received by *Classical and Quantum Gravity*: 17 February 2026
  - Revised: 6 May 2026
  - Accepted for publication: 9 June 2026
  - Published online (Gold Open Access): 7 July 2026
  - Issue publication date: 14 July 2026
- **Article & Figure License:** **Creative Commons Attribution 4.0 International (CC BY 4.0)** — [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/) (`© 2026 The Author(s). Published by IOP Publishing Ltd`).

---

## 2. BibTeX Citation

```bibtex
@article{Baxi2026CQG,
  author        = {Baxi, Preet and Leviton, Jessica and Morag, Eilam and Pitkin, Matthew and Riles, Keith},
  title         = {Monitoring of continuous-wave hardware injections in {LIGO} interferometers during the {O4} observing run},
  journal       = {Classical and Quantum Gravity},
  year          = {2026},
  volume        = {43},
  number        = {13},
  pages         = {135019},
  doi           = {10.1088/1361-6382/ae7adb},
  url           = {https://doi.org/10.1088/1361-6382/ae7adb},
  eprint        = {2601.09918},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.IM}
}
```

Machine-readable software and paper citation metadata are also provided in [`CITATION.cff`](../CITATION.cff).

---

## 3. Methodological Attribution & Collaboration Boundaries

The published paper reports **three complementary monitoring programs** developed across the University of Michigan, University of Glasgow / CEDAR Audio, and the LVK Continuous Waves working group:

| Monitoring Program | Primary Scope in Baxi et al. (2026) | Included in This Repository? |
| :--- | :--- | :--- |
| **Templated Matched-Filter Method** *(P. Baxi)* | Section 3.1, Section 4.1, Figures 1–9, Table 3 | **Yes** — full clean-room open-source implementation (`src/cw_templated/`) and CC BY 4.0 published O4a figures (Figs. 1–9) |
| **$\mathcal{F}$-statistic Method** *(`lalpulsar_ComputeFstatistic_v2`)* | Section 3.2, Section 4.2, Figures 10–13, Figs. 16–19, Table 3 | **Summary comparison only** — Table 3 metrics and published CC BY 4.0 comparison plots (Figs. 17 & 19) cited with full co-author credit; external code not duplicated |
| **Bayesian Inference Method** *(`CWInPy`, M. Pitkin)* | Section 3.3, Section 4.3, Figures 14–15, Figs. 16–19, Table 3 | **Summary comparison only** — Table 3 metrics and published CC BY 4.0 comparison plots (Figs. 17 & 19) cited with full co-author credit; external code not duplicated |

---

## 4. Doctoral Dissertation Status

This software and the templated matched-filter methodology form a core component of **Preet Baxi's doctoral research** in the Department of Physics at the University of Michigan.

- **Current Public Release Policy:** At the time of this release, **no unpublished or embargoed dissertation chapters, figures, or post-O4a private analyses are included** in this repository.
- **Future Addition Path:** Once the doctoral dissertation is publicly deposited and cleared for open redistribution (e.g., via University of Michigan Deep Blue with an explicit public license), authorized dissertation figures and chapter references can be added cleanly under a dedicated `docs/assets/dissertation/` directory and logged in [Figure Provenance](figure_provenance.md).

---

## 5. Funding & Facility Acknowledgments

As acknowledged in Baxi et al. (*Class. Quantum Grav.* **43**, 135019, 2026):

- Supported in part by U.S. National Science Foundation (NSF) Awards **`PHY-2110181`** and **`PHY-2408883`**.
- Based upon work supported by NSF's LIGO Laboratory, a major facility fully funded by the National Science Foundation (constructed and operated by Caltech and MIT under NSF grant **`PHY-0757058`**), with computational resources supported by NSF grants **`PHY-0757058`** and **`PHY-0823459`**, and international support from STFC (UK), the Max-Planck-Society (MPS), and the State of Niedersachsen/Germany.

---

## 6. Software vs. Figure Licensing

- **Source Code & Original Documentation (`src/`, `tests/`, `scripts/`, `docs/*.md`, synthetic & benchmark figures):** Licensed under the **MIT License** ([`LICENSE`](../LICENSE)).
- **Published LIGO O4a Research Figures (`docs/assets/published_results/*.png`):** Licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** as unmodified excerpts from Baxi et al., *Class. Quantum Grav.* **43**, 135019 (2026), DOI: `10.1088/1361-6382/ae7adb`. Any reuse of those figures must preserve attribution to the authors, article title, journal citation, DOI, and CC BY 4.0 license link.
