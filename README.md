# IL23-IL23R-Translational-Atlas

Passed internal AI review (2026-12-07).

[![Verified Reproducible](https://github.com/jmbailey-bio/IL23-IL23R-Translational-Atlas/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/IL23-IL23R-Translational-Atlas/actions/workflows/verify.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24947204.svg)](https://doi.org/10.5281/zenodo.24947204)

**Selective IL-23p19, Shared IL-12/23p40, and Oral IL-23R Blockade in Inflammatory Bowel Disease and Psoriasis**

* **Author:** Jacob M. Bailey (Independent Researcher) — ORCID [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772)
* **Preprint DOI:** [10.5281/zenodo.24947204](https://doi.org/10.5281/zenodo.24947204)
* **Preprint PDF:** [`IL23_IL23R_Translational_Atlas_Preprint.pdf`](IL23_IL23R_Translational_Atlas_Preprint.pdf)
* **Preprint Markdown:** [`IL23_IL23R_Translational_Atlas_Preprint.md`](IL23_IL23R_Translational_Atlas_Preprint.md)
* **Companion Page:** [https://jmbailey-bio.github.io/papers/il23-il23r-ibd-psoriasis.html](https://jmbailey-bio.github.io/papers/il23-il23r-ibd-psoriasis.html)

## Key Live-Verified Empirical Findings

1. **Mantel–Haenszel FAERS Stratification & Simpson's Paradox Audit (55,920 Globally Latest Cases):** Across 2024Q3–2026Q3 FAERS ASCII archives (27,344 disjoint IBD cases including 504 ustekinumab biosimilars), crude IBD active TB/NTM protection (OR 0.49) collapses to **null** under Region Mantel–Haenszel stratification (**MH-OR 0.89**, *p* = 0.825) and non-literature restriction (**OR 0.73**), and psoriasis NMSC enrichment collapses among HCPs (**OR 0.89**, *p* = 0.719). Conversely, lower **IBD opportunistic fungal** (**MH-OR 0.36**), **IBD herpes zoster** (**MH-OR 0.46**), and **psoriasis non-infectious pneumonia/ILD** (**MH-OR 0.31**) reporting robustly survive stratification.
2. **UC Hepatic Echo-Deduplication, Oral Icotrokinra & Combined DDI Calibration:** Removing six 2026Q3 literature/triplicate echo duplicates attenuates UC mirikizumab serious pure DILI to non-significance (**OR 3.34**, *p* = 0.122 vs. risankizumab; **OR 5.38**, *p* = 0.073 vs. ustekinumab), while post-launch UC guselkumab accrued **9** serious hepatic cases despite 0 narrow DILI codings. First-wave oral icotrokinra (ICOTYDE, NDA220149, approved **March 17, 2026**) accrued **177** psoriasis cases (**68.9%** HCP-reported, 0 coded DILI, 0 serious hepatic, 0 deaths). Combined cluster-plus-polypharmacy calibration collapses ustekinumab–thiopurine hepatotoxicity to **null (OR 1.92, *p* = 0.174)**, below intrinsic IBD thiopurine hepatotoxicity (**5.32%**).
3. **Human Genetics & 869-Patient (1,227-Sample) Multi-Cohort GEO Audit:** ClinVar records **76** *IL12RB1* and **19** *IL12B* P/LP MSMD variants versus **0** for *IL23A* and **0** for *IL23R* (p.Arg381Gln is Benign in ClinVar and protective in GWAS/UniProt VAR_029754). In UNIFI UC biopsies (n = 542), bulk mucosal *FCGR1A* (CD64) loses significance after neutrophil/ulceration adjustment (*p* = 0.102) and predicts placebo non-healing identically (**Treatment × *FCGR1A* interaction *p* = 0.732**).
4. **Six-Complex 8OE4 Superposition, Covalent Glycan Ablation & Deuterated TYK2 MMPs:** Superposing **6** antagonist complexes onto PDB 8OE4 resolves receptor-side versus cytokine-side steric exclusion, covalent mmCIF `_struct_conn` glycan retention yields a **+16.66 Å²** Site-3 shift in PDB 6WDQ, *IL23R* p.Arg381Gln sits 65 aa C-terminal to the FnIII-2 stalk (aa 316) and 263–357 aa distal to the D1 pocket (aa 24–118), and six Veber-compliant deuterated 1,2,4-triazol-3-yl deucravacitinib MMPs lower cLogP while preserving PDB 6NZP buried pharmacophores.

## Reproducible Pipeline Execution

```bash
pip install -r requirements.txt
python scripts/01_genomics_and_geo_cohorts.py
python scripts/02b_faers_ascii_and_dailymed.py
python scripts/03_pdb_il23_structural_forensics.py
python scripts/04_rdkit_il23_small_mol_benchmark.py
python scripts/05_generate_figures.py
python scripts/06_compose_preprint.py
python build_pdf.py
pytest -q
```

## License

MIT License (see [`LICENSE`](LICENSE)).
