#!/usr/bin/env python3
"""Offline unit, regression, statistical, structural, cheminformatics,
manuscript consistency, and path-hygiene tests for IL23-IL23R-Translational-Atlas.

Runs completely offline with zero network calls and zero warnings.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pymupdf
import pytest
from PIL import Image
from rdkit import Chem

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
MD_PATH = ROOT / "IL23_IL23R_Translational_Atlas_Preprint.md"
README_PATH = ROOT / "README.md"
PDF_PATH = ROOT / "IL23_IL23R_Translational_Atlas_Preprint.pdf"

_spec = importlib.util.spec_from_file_location("faers_core", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec and _spec.loader
faers_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(faers_core)


class _MockResp:
    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload or {})

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("not json")
        return self._payload


class _MockSess:
    def __init__(self, responses: list[_MockResp]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def get(self, *args, **kwargs) -> _MockResp:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


# ---------------------------------------------------------------------------
# 1. OpenFDA Strict Error-Handling & Statistical Core Tests (11 tests)
# ---------------------------------------------------------------------------

def test_openfda_404_not_found_returns_zero() -> None:
    sess = _MockSess([_MockResp(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}})])
    assert faers_core.fetch_openfda_count("patient.drug.medicinalproduct:TEST", session=sess) == 0


def test_openfda_404_endpoint_not_found_raises() -> None:
    sess = _MockSess([_MockResp(404, {"error": {"code": "ENDPOINT_NOT_FOUND", "message": "Bad endpoint"}})])
    with pytest.raises(RuntimeError, match="ENDPOINT_NOT_FOUND"):
        faers_core.fetch_openfda_count("test", session=sess)


def test_openfda_200_missing_meta_total_raises() -> None:
    sess = _MockSess([_MockResp(200, {"meta": {"results": {}}})])
    with pytest.raises(RuntimeError, match="meta.results.total"):
        faers_core.fetch_openfda_count("test", session=sess)


def test_openfda_429_exhausted_retries_raises() -> None:
    sess = _MockSess([_MockResp(429, {"error": {"code": "OVER_RATE_LIMIT"}}, "rate limited")] * 3)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        faers_core.fetch_openfda_json("https://api.fda.gov/drug/event.json", session=sess, max_retries=2)


def test_openfda_500_then_200_succeeds() -> None:
    sess = _MockSess([_MockResp(500, {}, "err"), _MockResp(200, {"meta": {"results": {"total": 42}}, "results": []})])
    assert faers_core.fetch_openfda_count("test", session=sess) == 42


def test_safe_fisher_nonzero_woolf_ci() -> None:
    res = faers_core.safe_fisher_2x2(20, 497, 16, 1633)
    assert res["or_method"] == "exact_unadjusted_woolf_ci"
    assert res["ci95_low"] < res["or_reported"] < res["ci95_high"]
    assert res["fisher_p"] < 1e-4


def test_safe_fisher_zero_cell_exact_conditional_mle() -> None:
    res = faers_core.safe_fisher_2x2(0, 177, 216, 3756)
    assert res["or_method"] == "exact_conditional_mle_zero_cell"
    assert res["or_reported"] == 0.0
    assert res["ci95_low"] == 0.0 and 0.0 < res["ci95_high"] < 1.0


def test_drop_overlap_strictly_disjoint() -> None:
    a = [{"safetyreportid": "1"}, {"safetyreportid": "2"}, {"safetyreportid": "3"}]
    b = [{"safetyreportid": "2"}, {"safetyreportid": "4"}]
    oa, ob, n_ov = faers_core.drop_overlap(a, b)
    assert n_ov == 1
    assert {r["safetyreportid"] for r in oa} & {r["safetyreportid"] for r in ob} == set()


def test_ustekinumab_biosimilar_token_detection() -> None:
    entry = {"medicinalproduct": "WEZLANA", "openfda": {"generic_name": ["USTEKINUMAB-AUUB"]}}
    assert faers_core.drug_entry_matches(entry, "USTEKINUMAB")
    assert faers_core.drug_entry_is_ustekinumab_biosimilar(entry)
    orig = {"medicinalproduct": "STELARA", "openfda": {"generic_name": ["USTEKINUMAB"]}}
    assert faers_core.drug_entry_matches(orig, "USTEKINUMAB")
    assert not faers_core.drug_entry_is_ustekinumab_biosimilar(orig)


def test_icotrokinra_does_not_match_vicoprofen() -> None:
    ico = {"medicinalproduct": "ICOTYDE", "openfda": {"generic_name": ["ICOTROKINRA"]}}
    vico = {"medicinalproduct": "VICOPROFEN", "openfda": {"generic_name": ["HYDROCODONE / IBUPROFEN"]}}
    assert faers_core.drug_entry_matches(ico, "ICOTROKINRA")
    assert not faers_core.drug_entry_matches(vico, "ICOTROKINRA")


def test_normalized_active_ingredient_collapses_brand_generic_duplicates() -> None:
    rec = {
        "patient": {
            "drug": [
                {"medicinalproduct": "STELARA", "openfda": {"generic_name": ["USTEKINUMAB"]}},
                {"medicinalproduct": "WEZLANA", "openfda": {"generic_name": ["USTEKINUMAB-AUUB"]}},
            ]
        }
    }
    assert faers_core.count_distinct_active_ingredients(rec) == 1


# ---------------------------------------------------------------------------
# 2. Genomics, ClinVar-UniProt & 4-Cohort GEO Regression Tests (8 tests)
# ---------------------------------------------------------------------------

def test_opentargets_separates_genetic_and_clinical_scores() -> None:
    df = pd.read_csv(RESULTS / "genomics_opentargets.csv")
    assert {"overall_score", "genetic_association_score", "clinical_known_drug_score"}.issubset(df.columns)
    il23r_cd = df[(df["gene_symbol"] == "IL23R") & (df["disease_label"] == "Crohn's disease")].iloc[0]
    il23a_cd = df[(df["gene_symbol"] == "IL23A") & (df["disease_label"] == "Crohn's disease")].iloc[0]
    assert il23r_cd["genetic_association_score"] > 0.90
    assert il23a_cd["clinical_known_drug_score"] > 0.95


def test_gnomad_constraint_present_for_all_9_genes() -> None:
    df = pd.read_csv(RESULTS / "genomics_target_constraint.csv")
    assert len(df) == 9
    assert df.set_index("gene_symbol").loc["STAT3", "lof_loeuf"] < 0.20


def test_clinvar_msmd_asymmetry_and_il23r_benign_vs_uniprot_protective() -> None:
    df = pd.read_csv(RESULTS / "genomics_clinical_variants.csv")
    msmd_rb1 = int(df[(df["gene_symbol"] == "IL12RB1") & (df["is_msmd_phenotype"])].shape[0])
    msmd_12b = int(df[(df["gene_symbol"] == "IL12B") & (df["is_msmd_phenotype"])].shape[0])
    msmd_23a = int(df[(df["gene_symbol"] == "IL23A") & (df["is_msmd_phenotype"])].shape[0])
    assert msmd_rb1 >= 50 and msmd_12b >= 15 and msmd_23a == 0
    r381 = df[(df["gene_symbol"] == "IL23R") & (df["rsid"] == "rs11209026")]
    assert len(r381) == 1
    row = r381.iloc[0]
    assert int(row["aa_position"]) == 381
    assert str(row["clinical_significance"]) == "Benign"
    assert int(row["gene_clinvar_protective_total"]) == 0
    assert "VAR_029754" in str(row["uniprot_variant_match"])
    assert "Cytoplasmic" in str(row["uniprot_domain"])


def test_uniprot_il23r_topology_boundaries() -> None:
    up = pd.read_csv(RESULTS / "uniprot_domain_features.csv")
    tm = up[(up["gene_symbol"] == "IL23R") & (up["feature_type"] == "Transmembrane")].iloc[0]
    cyto = up[(up["gene_symbol"] == "IL23R") & (up["feature_type"] == "Topological domain") & (up["description"].str.contains("Cytoplasmic", case=False))].iloc[0]
    assert int(tm["end_aa"]) < 381
    assert int(cyto["start_aa"]) <= 381 <= int(cyto["end_aa"])


def test_geo_four_cohorts_exact_869_unique_patients_and_1227_samples() -> None:
    gsum = pd.read_csv(RESULTS / "geo_cohort_summary.csv")
    assert set(gsum["cohort"]) == {"GSE206285", "GSE112366", "GSE212836", "GSE290870"}
    assert int(gsum["unique_patients"].sum()) == 869
    assert int(gsum["total_samples"].sum()) == 1227
    # Ensure inflated 988 donor count never regresses in Preprint or README
    assert "988" not in MD_PATH.read_text(encoding="utf-8")
    assert "988" not in README_PATH.read_text(encoding="utf-8")


def test_geo_unifi_fcgr1a_multivariable_and_placebo_interaction_null() -> None:
    df = pd.read_csv(RESULTS / "geo_unifi_fcgr1a_interaction.csv").set_index("model_id")
    assert df.loc["ust_univariate_fcgr1a", "or_per_sd"] > 2.0 and df.loc["ust_univariate_fcgr1a", "p_val"] < 1e-4
    assert df.loc["ust_adj_fcgr3b", "p_val"] > 0.05
    assert df.loc["ust_adj_ulceration_fcgr3b_s100a8_vil1", "p_val"] > 0.05
    assert df.loc["pbo_welch_fcgr1a_nr_vs_r", "beta_or_rho"] > 0.40 and df.loc["pbo_welch_fcgr1a_nr_vs_r", "p_val"] < 0.001
    assert df.loc["interaction_trt_x_FCGR1A", "p_val"] > 0.50


def test_geo_uc_cd64_and_osm_nonresponder_signal() -> None:
    geo = pd.read_csv(RESULTS / "geo_il23_pathway_validation.csv")
    nr_fcgr = geo[(geo["cohort"] == "GSE206285") & (geo["contrast"] == "UC_Ust_W8_MH_NonResp_vs_Resp") & (geo["gene_symbol"] == "FCGR1A")].iloc[0]
    nr_osm = geo[(geo["cohort"] == "GSE206285") & (geo["contrast"] == "UC_Ust_W8_MH_NonResp_vs_Resp") & (geo["gene_symbol"] == "OSM")].iloc[0]
    assert nr_fcgr["log2fc"] > 0.3 and nr_fcgr["bh_fdr_q"] < 0.001
    assert nr_osm["log2fc"] > 0.5 and nr_osm["bh_fdr_q"] < 0.001


def test_geo_cell_composition_audit_complete() -> None:
    gc = pd.read_csv(RESULTS / "geo_cell_composition_audit.csv")
    assert {"FCGR3B", "VIL1", "CD3D", "PTPRC"}.issubset(set(gc["gene_symbol"]))
    assert len(gc) >= 120


# ---------------------------------------------------------------------------
# 3. DailyMed 2026 Labels & Globally Deduplicated FAERS Tests (10 tests)
# ---------------------------------------------------------------------------

def test_dailymed_six_2026_labels_and_icotyde_march_17_approval() -> None:
    df = pd.read_csv(RESULTS / "fda_label_warnings.csv").set_index("brand")
    assert set(df.index) == {"SKYRIZI", "TREMFYA", "OMVOH", "ILUMYA", "STELARA", "ICOTYDE"}
    for b in ("SKYRIZI", "TREMFYA", "OMVOH"):
        assert bool(df.loc[b, "sec5_hepatotoxicity"]) is True
    for b in ("ILUMYA", "STELARA", "ICOTYDE"):
        assert bool(df.loc[b, "sec5_hepatotoxicity"]) is False
    assert bool(df.loc["STELARA", "sec5_pres"]) is True
    assert bool(df.loc["STELARA", "sec5_noninfectious_pneumonia"]) is True
    assert str(df.loc["ICOTYDE", "application_number"]) == "NDA220149"
    assert str(df.loc["ICOTYDE", "initial_marketing_date"]) == "2026-03-17"


def test_faers_global_latest_caseversion_exact_55920() -> None:
    fsum = json.loads((RESULTS / "faers_summary.json").read_text(encoding="utf-8"))
    assert int(fsum["total_dedup_il23_ibd_pso_cases"]) == 55920
    assert fsum["max_fda_date"] == "20260930"
    st = pd.read_csv(RESULTS / "faers_stratum_summary.csv")
    assert (st["n_a_disjoint"] == st["n_a_raw"] - st["n_overlap_dropped"]).all()


def test_faers_region_mh_tb_null_vs_fungal_zoster_pso_ild_survival() -> None:
    s = pd.read_csv(RESULTS / "faers_sensitivity_audit.csv")

    def row(cid: str, ep: str, st: str) -> pd.Series:
        return s[(s["comparison_id"] == cid) & (s["endpoint_id"] == ep) & (s["sensitivity_stratum"] == st)].iloc[0]

    # IBD Active TB/NTM Simpson's paradox collapses under Region MH and Non-Literature
    tb_mh = row("IBD_IL23P19_vs_UST", "active_tb_ntm_strict_comp", "MH_Region_US_EU_JP_Other")
    tb_nl = row("IBD_IL23P19_vs_UST", "active_tb_ntm_strict_comp", "Non_Literature_Only")
    assert tb_mh["or_reported"] > 0.70 and tb_mh["fisher_p"] > 0.50
    assert tb_nl["fisher_p"] > 0.20

    # Robust survival under Region MH stratification
    fung_mh = row("IBD_IL23P19_vs_UST", "opportunistic_fungal_comp", "MH_Region_US_EU_JP_Other")
    zost_mh = row("IBD_IL23P19_vs_UST", "herpes_zoster_pt", "MH_Region_US_EU_JP_Other")
    ild_pso_mh = row("PSO_IL23P19_vs_UST", "noninfectious_pneumonia_ild_comp", "MH_Region_US_EU_JP_Other")
    assert fung_mh["or_reported"] < 0.45 and fung_mh["fisher_p"] < 1e-5
    assert zost_mh["or_reported"] < 0.55 and zost_mh["fisher_p"] < 0.005
    assert ild_pso_mh["or_reported"] < 0.40 and ild_pso_mh["fisher_p"] < 0.001

    # PsO NMSC collapses to null among HCPs
    nmsc_hcp = row("PSO_IL23P19_vs_UST", "nmsc_malignancy_comp", "HCP_Reporter_Only")
    assert 0.70 < nmsc_hcp["or_reported"] < 1.15 and nmsc_hcp["fisher_p"] > 0.50


def test_faers_uc_mirikizumab_echo_audit_and_guselkumab_9_serious_hepatic() -> None:
    audit = pd.read_csv(RESULTS / "faers_uc_hepatic_case_audit.csv")
    miri_echoes = audit[(audit["cohort"] == "UC_MIRI") & (audit["is_echo_duplicate"] == True)]  # noqa: E712
    assert len(miri_echoes) == 6
    assert "27131433" in set(miri_echoes["caseid"].astype(str))
    gus_ser = audit[(audit["cohort"] == "UC_GUS_POST") & (audit["serious"] == True)]  # noqa: E712
    assert len(gus_ser) == 9

    s = pd.read_csv(RESULTS / "faers_sensitivity_audit.csv")
    m_risa = s[(s["comparison_id"] == "UC_MIRI_vs_RISA") & (s["endpoint_id"] == "dili_pt") & (s["sensitivity_stratum"] == "Echo_Dedup_Serious_only")].iloc[0]
    m_ust = s[(s["comparison_id"] == "UC_MIRI_vs_UST") & (s["endpoint_id"] == "dili_pt") & (s["sensitivity_stratum"] == "Echo_Dedup_Serious_only")].iloc[0]
    assert m_risa["fisher_p"] > 0.05
    assert m_ust["fisher_p"] > 0.05


def test_faers_pres_in_sensitivity_audit_with_echo_dedup() -> None:
    s = pd.read_csv(RESULTS / "faers_sensitivity_audit.csv")
    pr = s[(s["comparison_id"] == "IBD_IL23P19_vs_UST") & (s["endpoint_id"] == "pres_comp") & (s["sensitivity_stratum"] == "Echo_Dedup_Global")].iloc[0]
    assert int(pr["n_b_events"]) == 6
    fsum = json.loads((RESULTS / "faers_summary.json").read_text(encoding="utf-8"))
    assert "26155706" in fsum["ust_ibd_pres_lit_echo_caseids"]


def test_faers_icotyde_hcp_provenance_68_9_pct() -> None:
    dm = pd.read_csv(RESULTS / "faers_cohort_demographics.csv").set_index("cohort_id")
    assert int(dm.loc["PSO_ICOTRO_2026Q2_Q3", "n_cases"]) == 177
    assert dm.loc["PSO_ICOTRO_2026Q2_Q3", "pct_hp_reporter"] > 68.0
    assert dm.loc["PSO_ICOTRO_2026Q2_Q3", "pct_consumer_reporter"] < 20.0


def test_faers_ddi_combined_cluster_poly_collapses_ust_thiopurine_and_levo_negctrl() -> None:
    d = pd.read_csv(RESULTS / "faers_ddi_forensics.csv")
    negs = d[d["negative_control"] == True]  # noqa: E712
    assert len(negs) == 2
    assert (negs["n_unexposed_events"] > 0).all()
    assert (negs["n_exposed_events"] > 0).all()
    # Orthogonal Levothyroxine negative control collapses cleanly to null
    n1 = d[d["ddi_id"] == "DDI_NEGCTRL_RISA_LEVOTHYROXINE_ARTHRALGIA"].iloc[0]
    assert n1["combined_cluster_poly_p"] > 0.50
    # UST + thiopurine hepatotoxicity collapses to null under combined cluster+polypharmacy & sits below intrinsic thiopurine rate
    ut = d[d["ddi_id"] == "DDI_UST_THIOPURINE_HEPATIC"].iloc[0]
    assert int(ut["exposed_event_clusters"]) == 7
    assert ut["combined_cluster_poly_p"] > 0.05
    assert ut["pct_exposed_clustered"] < ut["intrinsic_codrug_pct"]


def test_faers_demographics_includes_biosimilars_and_icotrokinra() -> None:
    dm = pd.read_csv(RESULTS / "faers_cohort_demographics.csv").set_index("cohort_id")
    assert int(dm.loc["IBD_UST_2024Q3_2026Q3", "n_ustekinumab_biosimilar"]) > 400
    assert int(dm.loc["PSO_ICOTRO_2026Q2_Q3", "n_cases"]) == 177


def test_faers_duration_summary_has_valid_medians() -> None:
    dur = pd.read_csv(RESULTS / "faers_duration_summary.csv")
    assert len(dur) >= 15
    assert (dur["n_with_dates"] > 0).all()


def test_faers_sensitivity_includes_mh_and_init_fda_dt_strata() -> None:
    s = pd.read_csv(RESULTS / "faers_sensitivity_audit.csv")
    req = {"Global", "US_only", "Age_ge_60", "Serious_only", "Init_FDA_Date_PostWindow", "MH_Region_US_EU_JP_Other", "MH_Reporter_HP_CN_UNK", "Non_Literature_Only"}
    assert req.issubset(set(s["sensitivity_stratum"]))


# ---------------------------------------------------------------------------
# 4. 3D PDB Structural Forensics & Cheminformatics Tests (9 tests)
# ---------------------------------------------------------------------------

def test_pdb_nine_structures_glycans_fusions_and_ph_metadata() -> None:
    ps = pd.read_csv(RESULTS / "pdb_structure_summary.csv").set_index("pdb_id")
    assert set(ps.index) == {"8OE4", "6WDQ", "8UUI", "9MFG", "8UTK", "3HMX", "3D85", "5MJ3", "8C7M"}
    assert int(ps.loc["8OE4", "il23r_resolved_max_uniprot_aa"]) == 316
    assert int(ps.loc["6WDQ", "il23r_resolved_max_uniprot_aa"]) == 316
    assert bool(ps.loc["8OE4", "il23r_r381q_in_resolved_ecto"]) is False
    # True _struct_conn branched glycan counts
    assert int(ps.loc["8OE4", "n_stripped_glycans"]) == 8
    assert int(ps.loc["6WDQ", "n_stripped_glycans"]) == 10
    assert int(ps.loc["8UUI", "n_stripped_glycans"]) == 4
    assert int(ps.loc["3HMX", "n_stripped_glycans"]) == 5
    assert int(ps.loc["5MJ3", "n_stripped_glycans"]) == 5
    assert int(ps.loc["9MFG", "n_total_model_glycans"]) >= 39
    # Chimeric fusion & X-ray pH audit
    assert "Calmodulin" in str(ps.loc["8OE4", "construct_fusion_note"])
    assert str(ps.loc["3HMX", "crystallization_pH"]) == "Unspecified (X-ray)"
    assert str(ps.loc["8C7M", "crystallization_pH"]) == "Unspecified (X-ray)"


def test_pdb_6wdq_struct_conn_glycan_retention_delta_16_66() -> None:
    pi = pd.read_csv(RESULTS / "pdb_interface_sasa_summary.csv").set_index(["pdb_id", "interface_id"])
    delta = float(pi.loc[("6WDQ", "site3_il23r_p19"), "glycan_delta_bsa_A2"])
    assert 15.0 < delta < 18.5


def test_pdb_8utk_apo_non_fabrication_and_crystal_dimer_note() -> None:
    pi = pd.read_csv(RESULTS / "pdb_interface_sasa_summary.csv").set_index(["pdb_id", "interface_id"])
    assert float(pi.loc[("8UTK", "8UTK_apo_minibinder_monomer"), "bsa_glycan_stripped_A2"]) == 0.0
    note = str(pi.loc[("8UTK", "8UTK_apo_minibinder_monomer"), "top5_hotspots_uniprot"])
    assert "disulfides=" in note and "crystal_dimer_A_B_BSA=592.9" in note


def test_pdb_8oe4_superposition_selectivity_dichotomy() -> None:
    sup = pd.read_csv(RESULTS / "pdb_superposition_clashes.csv")
    s8 = sup[sup["reference_pdb"] == "8OE4"].set_index("mobile_pdb")
    assert len(s8) == 6
    assert s8.loc["8UUI", "clashes_lt2p5A_vs_IL23R"] > 50 and s8.loc["8UUI", "clashes_lt2p5A_vs_IL12Rb1"] == 0
    assert s8.loc["3D85", "clashes_lt2p5A_vs_IL23R"] > 2000 and s8.loc["3D85", "clashes_lt2p5A_vs_IL12Rb1"] == 0
    assert s8.loc["3HMX", "clashes_lt2p5A_vs_IL12Rb1"] > 500 and s8.loc["3HMX", "clashes_lt2p5A_vs_IL23R"] == 0
    assert s8.loc["9MFG", "epitope_jaccard"] > 0.65 and s8.loc["9MFG", "clashes_lt2p5A_vs_p19"] > 1000
    assert s8.loc["8C7M", "clashes_lt2p5A_vs_p40"] > 1000


def test_pdb_8uui_peptide_complete_sasa_zero_nans() -> None:
    pi = pd.read_csv(RESULTS / "pdb_interface_sasa_summary.csv").set_index(["pdb_id", "interface_id"])
    assert float(pi.loc[("8UUI", "8UUI_peptide_vs_p19"), "bsa_glycan_stripped_A2"]) > 500.0
    assert float(pi.loc[("8UUI", "8UUI_peptide_vs_p40"), "bsa_glycan_stripped_A2"]) == 0.0
    pep = pd.read_csv(RESULTS / "pdb_8uui_peptide_contact_profile.csv")
    assert pep[["apo_sasa_A2", "complex_sasa_A2", "delta_sasa_A2", "pct_buried"]].notna().all().all()
    w18 = pep[pep["seq_num"] == 18].iloc[0]
    assert w18["resname"] == "TRP" and w18["pct_buried"] > 90.0


def test_rdkit_reference_compounds_live_smiles_valid() -> None:
    df = pd.read_csv(RESULTS / "rdkit_reference_compounds.csv").set_index("name")
    assert len(df) == 12
    for name, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
        assert mol is not None, f"Invalid SMILES for {name}"
    ico = df.loc["Icotrokinra (ICOTYDE)"]
    assert ico["chembl_id"] == "CHEMBL6068124"
    assert ico["mw_da"] > 1800.0 and ico["tpsa_A2"] > 600.0 and ico["pains_alerts"] == 0


def test_rdkit_mmp_deuterated_124_triazol_3yl_smarts_and_veber() -> None:
    df = pd.read_csv(RESULTS / "rdkit_il23_mmp_hypotheses.csv")
    assert len(df) == 6
    assert (df["ro5_compliant"] == True).all()  # noqa: E712
    assert (df["veber_compliant"] == True).all()  # noqa: E712
    assert (df["tpsa_A2"] <= 140.0).all()
    assert (df["pains_alerts"] == 0).all()
    assert (df["brenk_alerts"] == 0).all()
    assert (df["n_unassigned_chiral"] == 0).all()
    assert (df["delta_clogp"] < 0.0).all()
    assert (df["tanimoto_vs_parent"] >= 0.75).all()

    smarts_3yl = Chem.MolFromSmarts("c1ccccc1-c2ncn([#6])n2")
    smarts_5yl = Chem.MolFromSmarts("c1ccccc1-c2ncnn2[#6]")
    smarts_cd3 = Chem.MolFromSmarts("[2H]C([2H])([2H])NC(=O)c1nnc(NC(=O))cc1Nc2c(OC)cccc2")
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
        assert mol is not None
        assert mol.HasSubstructMatch(smarts_3yl), f"{row['mmp_id']} missing 1,2,4-triazol-3-yl!"
        assert not mol.HasSubstructMatch(smarts_5yl), f"{row['mmp_id']} has wrong triazol-5-yl!"
        assert mol.HasSubstructMatch(smarts_cd3), f"{row['mmp_id']} lost [2H]3 or ortho-OMe!"


def test_modality_biophysical_ladder_clean_8uui_entry() -> None:
    lad = pd.read_csv(RESULTS / "il23_modality_biophysical_ladder.csv")
    assert len(lad) == 6
    assert lad["approx_mw_da"].min() < 500.0 and lad["approx_mw_da"].max() > 100000.0
    uui_row = lad[lad["verified_id"].str.contains("8UUI")].iloc[0]
    assert "p40 edge" not in str(uui_row["target_site"])
    assert "550.0" in str(uui_row["tpsa_or_bsa_note"])


# ---------------------------------------------------------------------------
# 5. Bibliography, Preprint Integrity, Visual Assets & Path Hygiene Tests (9 tests)
# ---------------------------------------------------------------------------

def test_pubmed_live_json_martinez_30578351_and_no_kong_sppl2a() -> None:
    pm = json.loads((RESULTS / "pubmed_references_live.json").read_text(encoding="utf-8"))
    assert len(pm) == 31
    assert "30578351" in pm
    assert "31318208" in pm
    assert "30127434" not in pm
    assert "et al" not in pm["42107795"]["authors"]
    for pmid, rec in pm.items():
        assert rec["vancouver"].endswith(".")
        assert f"PMID: {pmid}" in rec["vancouver"]
        assert "Retracted" not in rec["vancouver"]


def test_manuscript_sequential_vancouver_and_zero_uncited() -> None:
    txt = MD_PATH.read_text(encoding="utf-8")
    body, refs = re.split(r"^##\s+References\s*$", txt, maxsplit=1, flags=re.M)
    ref_nums = [int(m) for m in re.findall(r"^(\d+)\.\s+", refs, flags=re.M)]
    assert ref_nums == list(range(1, len(ref_nums) + 1))
    assert len(ref_nums) == 37
    assert "30578351" in refs and "30127434" not in refs
    for zdoi in ("24915213", "24919554", "24925603", "24935903", "24943304"):
        assert f"10.5281/zenodo.{zdoi}" in refs


def test_manuscript_human_readability_and_no_unicode_log2() -> None:
    txt = MD_PATH.read_text(encoding="utf-8")
    assert "log₂" not in txt
    assert "Filgotinib" in txt and "Budesonide" in txt
    title = re.search(r"^#\s+(.+)$", txt, flags=re.M).group(1)
    assert len(title.split()) <= 18
    abs_txt = re.search(r"^##\s+Abstract\s*\n(.*?)\n---", txt, flags=re.S | re.M).group(1)
    assert 150 <= len(abs_txt.split()) <= 250
    prose = re.split(r"^##\s+Data & Code Availability", txt, maxsplit=1, flags=re.M)[0]
    prose_nobars = "\n".join(l for l in prose.splitlines() if not l.lstrip().startswith(("|", "#", ">")))
    assert len(re.findall(r"`[^`\n]+`", prose_nobars)) == 0


def test_four_400dpi_figures_exist_and_high_res() -> None:
    expected = [
        "fig1_genetics_and_transcriptomics.png",
        "fig2_faers_ibd_psoriasis_safety.png",
        "fig3_pdb_structural_superposition.png",
        "fig4_oral_modality_and_mmp_benchmark.png",
    ]
    for fn in expected:
        p = FIGS / fn
        assert p.exists() and p.stat().st_size > 100_000
        with Image.open(p) as im:
            w, h = im.size
            assert w >= 2800 and h >= 1800


def test_pdf_all_pages_balanced_under_40pct_blank() -> None:
    assert PDF_PATH.exists() and PDF_PATH.stat().st_size > 500_000
    doc = pymupdf.open(PDF_PATH)
    assert 10 <= doc.page_count <= 12
    for i, page in enumerate(doc, start=1):
        words = [w for w in page.get_text("words") if 30 < w[1] and w[3] < 762]
        imgs = page.get_image_info(xrefs=True)
        max_y = max([w[3] for w in words] + [im["bbox"][3] for im in imgs])
        blank_pct = 100.0 * (1.0 - (max_y - 33.0) / (758.0 - 33.0))
        assert blank_pct < 40.0, f"PDF page {i} has excessive blank area: {blank_pct:.1f}%"
    doc.close()


def test_zero_local_path_leaks_in_tracked_text_files() -> None:
    skip = {".cache", "__pycache__", ".git", ".pytest_cache"}
    leak_re = re.compile(r"(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)", re.I)
    text_exts = {".py", ".md", ".csv", ".json", ".cff", ".txt", ".yml", ".yaml"}
    for p in ROOT.rglob("*"):
        if any(s in p.parts for s in skip) or not p.is_file() or p.name == "PI_Outreach_Email_Draft.md":
            continue
        if p.suffix.lower() not in text_exts:
            continue
        if p.name == "test_il23_pipeline.py" or p.name == "verify.yml":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        assert not leak_re.search(txt), f"Local path/user leak found in {p.relative_to(ROOT)}"


def test_zero_local_path_leaks_in_png_metadata_and_pdf_text() -> None:
    leak_re = re.compile(r"(/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)", re.I)
    for png in FIGS.glob("*.png"):
        with Image.open(png) as im:
            meta_blob = json.dumps({str(k): str(v) for k, v in im.info.items()})
            assert not leak_re.search(meta_blob), f"PNG metadata leak in {png.name}"
    doc = pymupdf.open(PDF_PATH)
    pdf_meta = json.dumps(doc.metadata or {})
    assert not leak_re.search(pdf_meta), "PDF metadata path leak!"
    for i, page in enumerate(doc, start=1):
        assert not leak_re.search(page.get_text("text")), f"PDF page {i} path leak!"
    doc.close()


def test_gitignore_excludes_private_and_cache_files() -> None:
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for req in (".cache/", "__pycache__/", "*.pyc", ".DS_Store", "PI_Outreach_Email_Draft.md"):
        assert req in gi
