#!/usr/bin/env python3
"""Shared statistical engine, OpenFDA error-handling client, MedDRA endpoint
definitions, indication-restricted IBD/psoriasis DDI scenarios, and FDA label
parsers for selective IL-23p19 antagonists (risankizumab, guselkumab,
mirikizumab, tildrakizumab), oral IL-23R blockade (icotrokinra), and shared
IL-12/23p40 blockade (ustekinumab + 2025-2026 biosimilars).

OpenFDA JSON policy:
  - HTTP 404 with error.code == "NOT_FOUND" and "No matches found" -> 0
  - Any other HTTP/API error (ENDPOINT_NOT_FOUND, 429 after retries, missing
    meta.results.total) -> raise RuntimeError (never coerced to 0).

All zero-cell 2x2 odds ratios use exact conditional MLE bounds via
scipy.stats.contingency.odds_ratio(kind="conditional") rather than inflated
Haldane-Anscombe point estimates on zero-event cells.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import stats
from scipy.stats.contingency import odds_ratio as scipy_odds_ratio
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

USER_AGENT = "IL23-IL23R-Translational-Atlas/1.0 (academic)"

# Drug matching tokens (case-insensitive substring match on FAERS drugname + prod_ai)
DRUGS: dict[str, tuple[str, ...]] = {
    "RISANKIZUMAB": ("RISANKIZUMAB", "SKYRIZI", "ABBV-066"),
    "GUSELKUMAB": ("GUSELKUMAB", "TREMFYA", "CNTO 1959"),
    "MIRIKIZUMAB": ("MIRIKIZUMAB", "OMVOH", "LY3074828"),
    "TILDRAKIZUMAB": ("TILDRAKIZUMAB", "ILUMYA", "ILUMETRI", "MK-3222"),
    "USTEKINUMAB": (
        "USTEKINUMAB",
        "STELARA",
        "WEZLANA",
        "PYZCHIVA",
        "OTULFI",
        "SELARSDI",
        "YESINTEK",
        "IMULDOSA",
        "STEQEYMA",
        "STEQUYMA",
        "STARJEMZA",
        "USTEKNM",
    ),
    "ICOTROKINRA": ("ICOTROKINRA", "ICOTYDE", "JNJ-2113", "JNJ-77242113"),
}

USTEKINUMAB_BIOSIMILAR_TOKENS: tuple[str, ...] = (
    "USTEKINUMAB-AUUB",
    "USTEKINUMAB-TTWE",
    "USTEKINUMAB-AAUZ",
    "USTEKINUMAB-AEKN",
    "USTEKINUMAB-STBA",
    "USTEKINUMAB-KFCE",
    "USTEKINUMAB-HMNY",
    "USTEKINUMAB-SRLF",
    "WEZLANA",
    "PYZCHIVA",
    "OTULFI",
    "SELARSDI",
    "YESINTEK",
    "IMULDOSA",
    "STEQEYMA",
    "STEQUYMA",
    "STARJEMZA",
)

CLASS_MEMBERS: dict[str, tuple[str, ...]] = {
    "IL23P19_IBD_CLASS": ("RISANKIZUMAB", "GUSELKUMAB", "MIRIKIZUMAB"),
    "IL23P19_PSO_CLASS": ("RISANKIZUMAB", "GUSELKUMAB", "TILDRAKIZUMAB"),
}

# Exact normalized MedDRA Preferred Terms for UC, CD, IBD, and Psoriasis
UC_INDICATIONS: set[str] = {
    "COLITIS ULCERATIVE",
    "ULCERATIVE COLITIS",
    "PROCTITIS ULCERATIVE",
    "PANCOLITIS ULCERATIVE",
    "COLITIS ULCERATIVE EXACERBATION",
}

CD_INDICATIONS: set[str] = {
    "CROHN'S DISEASE",
    "CROHNS DISEASE",
    "CROHN DISEASE",
    "CROHN'S COLITIS",
    "ILEITIS",
}

IBD_INDICATIONS: set[str] = UC_INDICATIONS | CD_INDICATIONS | {
    "INFLAMMATORY BOWEL DISEASE",
}

PSO_INDICATIONS: set[str] = {
    "PSORIASIS",
    "PLAQUE PSORIASIS",
    "GUTTATE PSORIASIS",
    "PUSTULAR PSORIASIS",
    "ERYTHRODERMIC PSORIASIS",
    "SCALP PSORIASIS",
    "NAIL PSORIASIS",
    "PALMOPLANTAR PSORIASIS",
    "GENITAL PSORIASIS",
}

INDICATION_SETS: dict[str, set[str]] = {
    "UC": UC_INDICATIONS,
    "CD": CD_INDICATIONS,
    "IBD": IBD_INDICATIONS,
    "PSO": PSO_INDICATIONS,
}

# Pre-specified safety endpoints: pure MedDRA PTs strictly separated from composite clusters & outcome flags
ENDPOINTS: list[dict[str, Any]] = [
    {
        "endpoint_id": "dili_pt",
        "label": "Drug-induced liver injury (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"DRUG-INDUCED LIVER INJURY"},
        "domain": "Hepatotoxicity / DILI",
    },
    {
        "endpoint_id": "hepatic_enzyme_inc_pt",
        "label": "Hepatic enzyme increased (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"HEPATIC ENZYME INCREASED"},
        "domain": "Hepatotoxicity / DILI",
    },
    {
        "endpoint_id": "transaminases_inc_pt",
        "label": "Transaminases increased (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"TRANSAMINASES INCREASED"},
        "domain": "Hepatotoxicity / DILI",
    },
    {
        "endpoint_id": "hepatitis_pt",
        "label": "Hepatitis (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"HEPATITIS"},
        "domain": "Hepatotoxicity / DILI",
    },
    {
        "endpoint_id": "hepatic_broad_comp",
        "label": "Hepatotoxicity / DILI / transaminitis (broad composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "DRUG-INDUCED LIVER INJURY",
            "HEPATIC ENZYME INCREASED",
            "TRANSAMINASES INCREASED",
            "ALANINE AMINOTRANSFERASE INCREASED",
            "ASPARTATE AMINOTRANSFERASE INCREASED",
            "LIVER FUNCTION TEST INCREASED",
            "LIVER FUNCTION TEST ABNORMAL",
            "HEPATITIS",
            "HEPATITIS ACUTE",
            "HEPATITIS TOXIC",
            "HEPATOTOXICITY",
            "LIVER INJURY",
            "HEPATOCELLULAR INJURY",
            "CHOLESTATIC LIVER INJURY",
            "MIXED LIVER INJURY",
            "HEPATIC FAILURE",
            "ACUTE HEPATIC FAILURE",
            "BLOOD BILIRUBIN INCREASED",
            "HYPERBILIRUBINAEMIA",
            "JAUNDICE",
            "GAMMA-GLUTAMYLTRANSFERASE INCREASED",
            "BLOOD ALKALINE PHOSPHATASE INCREASED",
            "HEPATIC FUNCTION ABNORMAL",
            "CHOLESTASIS",
        },
        "domain": "Hepatotoxicity / DILI",
    },
    {
        "endpoint_id": "tuberculosis_mycobacterial_comp",
        "label": "Tuberculosis / mycobacterial infection or screening (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "TUBERCULOSIS",
            "PULMONARY TUBERCULOSIS",
            "LATENT TUBERCULOSIS",
            "DISSEMINATED TUBERCULOSIS",
            "EXTRAPULMONARY TUBERCULOSIS",
            "LYMPH NODE TUBERCULOSIS",
            "PERITONEAL TUBERCULOSIS",
            "INTESTINAL TUBERCULOSIS",
            "MYCOBACTERIUM AVIUM COMPLEX INFECTION",
            "ATYPICAL MYCOBACTERIAL INFECTION",
            "MYCOBACTERIAL INFECTION",
            "MYCOBACTERIUM TUBERCULOSIS COMPLEX TEST POSITIVE",
            "TUBERCULIN TEST POSITIVE",
            "INTERFERON GAMMA RELEASE ASSAY POSITIVE",
        },
        "domain": "Infections / Mycobacterial",
    },
    {
        "endpoint_id": "active_tb_ntm_strict_comp",
        "label": "Active tuberculosis / NTM disease (strict composite, excl. latent)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "TUBERCULOSIS",
            "PULMONARY TUBERCULOSIS",
            "DISSEMINATED TUBERCULOSIS",
            "EXTRAPULMONARY TUBERCULOSIS",
            "LYMPH NODE TUBERCULOSIS",
            "PERITONEAL TUBERCULOSIS",
            "INTESTINAL TUBERCULOSIS",
            "MYCOBACTERIUM AVIUM COMPLEX INFECTION",
            "ATYPICAL MYCOBACTERIAL INFECTION",
            "MYCOBACTERIAL INFECTION",
        },
        "domain": "Infections / Mycobacterial",
    },
    {
        "endpoint_id": "herpes_zoster_pt",
        "label": "Herpes zoster (pure PT)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"HERPES ZOSTER"},
        "domain": "Infections / Mycobacterial",
    },
    {
        "endpoint_id": "opportunistic_fungal_comp",
        "label": "Opportunistic / fungal / Candida infection (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "OPPORTUNISTIC INFECTION",
            "CANDIDIASIS",
            "ORAL CANDIDIASIS",
            "OESOPHAGEAL CANDIDIASIS",
            "VULVOVAGINAL CANDIDIASIS",
            "FUNGAL INFECTION",
            "ASPERGILLOSIS",
            "PNEUMOCYSTIS JIROVECII PNEUMONIA",
            "HISTOPLASMOSIS",
            "CRYPTOCOCCOSIS",
            "COCCIDIOIDOMYCOSIS",
            "CYTOMEGALOVIRUS INFECTION",
            "CYTOMEGALOVIRUS COLITIS",
            "LISTERIOSIS",
        },
        "domain": "Infections / Mycobacterial",
    },
    {
        "endpoint_id": "serious_infection_pneumonia_sepsis_comp",
        "label": "Pneumonia / sepsis / enteric bacterial infection (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "PNEUMONIA",
            "PNEUMONIA BACTERIAL",
            "SEPSIS",
            "SEPTIC SHOCK",
            "UROSEPSIS",
            "BACTERAEMIA",
            "CELLULITIS",
            "ABSCESS",
            "ANAL ABSCESS",
            "PERIANAL ABSCESS",
            "ABDOMINAL ABSCESS",
            "CLOSTRIDIUM DIFFICILE INFECTION",
            "CLOSTRIDIUM DIFFICILE COLITIS",
            "CLOSTRIDIOIDES DIFFICILE INFECTION",
            "DIVERTICULITIS",
        },
        "domain": "Infections / Mycobacterial",
    },
    {
        "endpoint_id": "noninfectious_pneumonia_ild_comp",
        "label": "Non-infectious pneumonia / ILD / pneumonitis (STELARA Sec 5.8)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "INTERSTITIAL LUNG DISEASE",
            "PNEUMONITIS",
            "EOSINOPHILIC PNEUMONIA",
            "CRYPTOGENIC ORGANISING PNEUMONIA",
            "ALVEOLITIS",
            "ALLERGIC ALVEOLITIS",
            "PULMONARY FIBROSIS",
            "NON-INFECTIOUS PNEUMONIA",
            "ACUTE INTERSTITIAL PNEUMONITIS",
        },
        "domain": "Pulmonary / CNS Label Warnings",
    },
    {
        "endpoint_id": "pres_comp",
        "label": "PRES / RPLS (STELARA Sec 5.6)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "POSTERIOR REVERSIBLE ENCEPHALOPATHY SYNDROME",
            "REVERSIBLE POSTERIOR LEUKOENCEPHALOPATHY SYNDROME",
        },
        "domain": "Pulmonary / CNS Label Warnings",
    },
    {
        "endpoint_id": "nmsc_malignancy_comp",
        "label": "Non-melanoma skin cancer (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "BASAL CELL CARCINOMA",
            "SQUAMOUS CELL CARCINOMA OF SKIN",
            "SKIN CANCER",
            "BOWEN'S DISEASE",
            "KERATOACANTHOMA",
        },
        "domain": "Malignancy / Cardiovascular",
    },
    {
        "endpoint_id": "lymphoma_hematologic_comp",
        "label": "Lymphoma / hematologic malignancy (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "LYMPHOMA",
            "NON-HODGKIN'S LYMPHOMA",
            "HODGKIN'S DISEASE",
            "DIFFUSE LARGE B-CELL LYMPHOMA",
            "B-CELL LYMPHOMA",
            "T-CELL LYMPHOMA",
            "FOLLICULAR LYMPHOMA",
            "MANTLE CELL LYMPHOMA",
            "LEUKAEMIA",
            "ACUTE MYELOID LEUKAEMIA",
            "CHRONIC LYMPHOCYTIC LEUKAEMIA",
        },
        "domain": "Malignancy / Cardiovascular",
    },
    {
        "endpoint_id": "mace_cardiovascular_comp",
        "label": "Major adverse cardiovascular events / MACE (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "MYOCARDIAL INFARCTION",
            "ACUTE MYOCARDIAL INFARCTION",
            "CEREBROVASCULAR ACCIDENT",
            "ISCHAEMIC STROKE",
            "HAEMORRHAGIC STROKE",
            "TRANSIENT ISCHAEMIC ATTACK",
            "ACUTE CORONARY SYNDROME",
            "CARDIAC ARREST",
        },
        "domain": "Malignancy / Cardiovascular",
    },
    {
        "endpoint_id": "ibd_flare_worsening_comp",
        "label": "IBD flare / worsening / bowel complication (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "COLITIS ULCERATIVE",
            "CROHN'S DISEASE",
            "INFLAMMATORY BOWEL DISEASE",
            "CONDITION AGGRAVATED",
            "HAEMATOCHEZIA",
            "DIARRHOEA HAEMORRHAGIC",
            "INTESTINAL OBSTRUCTION",
            "SMALL INTESTINAL OBSTRUCTION",
            "INTESTINAL PERFORATION",
            "COLECTOMY",
            "TOXIC MEGACOLON",
        },
        "domain": "Disease Activity / Immunogenicity",
    },
    {
        "endpoint_id": "paradoxical_psoriasis_comp",
        "label": "Paradoxical psoriasis / psoriasiform eruption (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "PSORIASIS",
            "PUSTULAR PSORIASIS",
            "PALMOPLANTAR PUSTULOSIS",
            "DERMATITIS PSORIASIFORM",
            "PSORIATIC ARTHROPATHY",
        },
        "domain": "Disease Activity / Immunogenicity",
    },
    {
        "endpoint_id": "hypersensitivity_anaphylaxis_comp",
        "label": "Hypersensitivity / anaphylaxis / angioedema (composite)",
        "kind": "composite",
        "mode": "pt_set",
        "pts": {
            "HYPERSENSITIVITY",
            "ANAPHYLACTIC REACTION",
            "ANAPHYLACTIC SHOCK",
            "ANGIOEDEMA",
            "DRUG HYPERSENSITIVITY",
            "URTICARIA",
        },
        "domain": "Disease Activity / Immunogenicity",
    },
    {
        "endpoint_id": "fatal_outcome_death",
        "label": "All-cause fatal outcome (seriousnessdeath=1)",
        "kind": "outcome_flag",
        "mode": "death_flag",
        "pts": set(),
        "domain": "Disease Activity / Immunogenicity",
    },
]
AUX_ENDPOINTS: list[dict[str, Any]] = [
    {
        "endpoint_id": "arthralgia_pt",
        "label": "Arthralgia (pure PT, negative-control endpoint)",
        "kind": "pure_pt",
        "mode": "pt_set",
        "pts": {"ARTHRALGIA"},
        "domain": "Negative Control Calibration",
    },
]
ENDPOINT_BY_ID = {ep["endpoint_id"]: ep for ep in (ENDPOINTS + AUX_ENDPOINTS)}

# Indication-restricted IBD co-therapy DDI scenarios (2024Q3-2026Q3) + 2 non-vacuous negative controls
DDI_SCENARIOS: list[dict[str, Any]] = [
    {
        "ddi_id": "DDI_IL23P19_STEROID_INFECT",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "Corticosteroids (systemic / budesonide)",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "BUDESONIDE", "HYDROCORTISONE", "DEXAMETHASONE"),
        "event_id": "serious_infection_pneumonia_sepsis_comp",
        "negative_control": False,
        "label_anchor": "SKYRIZI/TREMFYA/OMVOH Sec 5 Infections (additive immunosuppression / IBD severity channeling; includes budesonide & hydrocortisone)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_STEROID_HEPATIC",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "Corticosteroids (systemic / budesonide)",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "BUDESONIDE", "HYDROCORTISONE", "DEXAMETHASONE"),
        "event_id": "hepatic_broad_comp",
        "negative_control": False,
        "label_anchor": "OMVOH Sec 5.4 / SKYRIZI Sec 5.4 / TREMFYA Sec 5.4 Hepatotoxicity co-therapy audit (includes budesonide & hydrocortisone)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_THIOPURINE_HEPATIC",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "Thiopurines (azathioprine / 6-MP)",
        "codrug_generics": ("AZATHIOPRINE", "MERCAPTOPURINE", "IMURAN", "PURINETHOL"),
        "event_id": "hepatic_broad_comp",
        "negative_control": False,
        "label_anchor": "Additive hepatotoxicity hypothesis (thiopurine DILI + IL-23p19 hepatic monitoring)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_THIOPURINE_INFECT",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "Thiopurines (azathioprine / 6-MP)",
        "codrug_generics": ("AZATHIOPRINE", "MERCAPTOPURINE", "IMURAN", "PURINETHOL"),
        "event_id": "serious_infection_pneumonia_sepsis_comp",
        "negative_control": False,
        "label_anchor": "Combined immunomodulator + anti-IL-23p19 serious infection audit",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_MTX_HEPATIC",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "Methotrexate",
        "codrug_generics": ("METHOTREXATE", "TREXALL", "OTREXUP", "RASUVO"),
        "event_id": "hepatic_broad_comp",
        "negative_control": False,
        "label_anchor": "Additive methotrexate hepatotoxicity + IL-23p19 hepatic transaminitis audit",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_JAK_ZOSTER",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "JAK inhibitors (upadacitinib / tofacitinib)",
        "codrug_generics": ("UPADACITINIB", "TOFACITINIB", "FILGOTINIB", "RINVOQ", "XELJANZ"),
        "event_id": "herpes_zoster_pt",
        "negative_control": False,
        "label_anchor": "Dual-advanced IBD therapy (IL-23p19 + JAKi) herpes zoster reactivation risk",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_IL23P19_JAK_INFECT",
        "index_drug": "IL23P19_IBD_CLASS",
        "codrug_label": "JAK inhibitors (upadacitinib / tofacitinib)",
        "codrug_generics": ("UPADACITINIB", "TOFACITINIB", "FILGOTINIB", "RINVOQ", "XELJANZ"),
        "event_id": "serious_infection_pneumonia_sepsis_comp",
        "negative_control": False,
        "label_anchor": "Dual-advanced IBD therapy (IL-23p19 + JAKi) serious bacterial/opportunistic infection audit",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_UST_STEROID_INFECT",
        "index_drug": "USTEKINUMAB",
        "codrug_label": "Corticosteroids (systemic / budesonide)",
        "codrug_generics": ("PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "BUDESONIDE", "HYDROCORTISONE", "DEXAMETHASONE"),
        "event_id": "serious_infection_pneumonia_sepsis_comp",
        "negative_control": False,
        "label_anchor": "STELARA Sec 5.1 Infections + Sec 7.1 Concomitant immunosuppressive therapy (includes budesonide & hydrocortisone)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_UST_THIOPURINE_HEPATIC",
        "index_drug": "USTEKINUMAB",
        "codrug_label": "Thiopurines (azathioprine / 6-MP)",
        "codrug_generics": ("AZATHIOPRINE", "MERCAPTOPURINE", "IMURAN", "PURINETHOL"),
        "event_id": "hepatic_broad_comp",
        "negative_control": False,
        "label_anchor": "STELARA + thiopurine hepatic audit (calibrated vs. cluster+polypharmacy & intrinsic IBD thiopurine baseline)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_UST_JAK_ZOSTER",
        "index_drug": "USTEKINUMAB",
        "codrug_label": "JAK inhibitors (upadacitinib / tofacitinib)",
        "codrug_generics": ("UPADACITINIB", "TOFACITINIB", "FILGOTINIB", "RINVOQ", "XELJANZ"),
        "event_id": "herpes_zoster_pt",
        "negative_control": False,
        "label_anchor": "Dual-advanced IBD therapy (ustekinumab + JAKi) herpes zoster benchmark",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_NEGCTRL_RISA_LEVOTHYROXINE_ARTHRALGIA",
        "index_drug": "RISANKIZUMAB",
        "codrug_label": "Levothyroxine (negative control)",
        "codrug_generics": ("LEVOTHYROXINE", "SYNTHROID", "LEVOXYL", "EUTHYROX", "TIROSINT", "UNITHROID"),
        "event_id": "arthralgia_pt",
        "negative_control": True,
        "label_anchor": "Pre-specified orthogonal non-vacuous negative control (thyroid replacement; positive background arthralgia rate, zero mechanistic DDI)",
        "window": ("20240701", "IBD"),
    },
    {
        "ddi_id": "DDI_NEGCTRL_RISA_VITD_ZOSTER",
        "index_drug": "RISANKIZUMAB",
        "codrug_label": "Vitamin D / calcium (frailty negative control)",
        "codrug_generics": ("CHOLECALCIFEROL", "ERGOCALCIFEROL", "VITAMIN D", "CALCIUM CARBONATE", "COLECALCIFEROL"),
        "event_id": "herpes_zoster_pt",
        "negative_control": True,
        "label_anchor": "Pre-specified non-vacuous negative control illustrating residual age/frailty confounding even after >=2-drug polypharmacy restriction",
        "window": ("20240701", "IBD"),
    },
]


# ---------------------------------------------------------------------------
# Strict OpenFDA JSON client (used for live verification & unit tests)
# ---------------------------------------------------------------------------

def fetch_openfda_json(
    url: str,
    params: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    max_retries: int = 3,
    timeout: int = 30,
) -> dict[str, Any]:
    """Fetch OpenFDA JSON strictly separating legitimate 0-match NOT_FOUND from real API errors."""
    sess = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(max_retries):
        resp = sess.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        try:
            payload = resp.json()
        except Exception:
            payload = {}

        if resp.status_code == 404:
            err = payload.get("error") or {}
            code = str(err.get("code", "")).upper()
            msg = str(err.get("message", ""))
            if code == "NOT_FOUND" and "no matches found" in msg.lower():
                return {"meta": {"results": {"total": 0}}, "results": []}
            raise RuntimeError(f"OpenFDA HTTP 404 error ({code or 'UNKNOWN'}): {msg or resp.text[:200]}")

        if resp.status_code == 200:
            if "error" in payload:
                err = payload["error"]
                raise RuntimeError(f"OpenFDA API error payload: {err}")
            if "meta" not in payload or "results" not in payload.get("meta", {}):
                raise RuntimeError(f"Malformed OpenFDA payload missing meta.results: {str(payload)[:200]}")
            return payload

        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = RuntimeError(f"OpenFDA HTTP {resp.status_code}: {resp.text[:200]}")
            if attempt + 1 < max_retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise last_err

        raise RuntimeError(f"OpenFDA unexpected HTTP {resp.status_code}: {resp.text[:200]}")

    raise RuntimeError(f"OpenFDA retries exhausted: {last_err}")


def fetch_openfda_count(
    search_expr: str,
    session: requests.Session | None = None,
    endpoint: str = "https://api.fda.gov/drug/event.json",
) -> int:
    payload = fetch_openfda_json(endpoint, params={"search": search_expr, "limit": 1}, session=session)
    total = payload.get("meta", {}).get("results", {}).get("total")
    if total is None:
        raise RuntimeError(f"Missing meta.results.total for search={search_expr}")
    return int(total)


# ---------------------------------------------------------------------------
# Record Matching, Deduplication, Clustering & Exact Conditional 2x2 Stats
# ---------------------------------------------------------------------------

def norm_ind(val: Any) -> str:
    return " ".join(str(val or "").upper().split())


def drug_entry_matches(drug_entry: dict[str, Any], target: str) -> bool:
    members = CLASS_MEMBERS.get(target, (target,))
    gen_list = [str(x).upper() for x in ((drug_entry.get("openfda") or {}).get("generic_name") or [])]
    blob = " ".join([str(drug_entry.get("medicinalproduct") or "").upper()] + gen_list)
    for m in members:
        tokens = DRUGS[m]
        if any(tok in blob for tok in tokens):
            return True
    return False


def drug_entry_is_ustekinumab_biosimilar(drug_entry: dict[str, Any]) -> bool:
    gen_list = [str(x).upper() for x in ((drug_entry.get("openfda") or {}).get("generic_name") or [])]
    blob = " ".join([str(drug_entry.get("medicinalproduct") or "").upper()] + gen_list)
    return any(tok in blob for tok in USTEKINUMAB_BIOSIMILAR_TOKENS)


def record_matches_drug(rec: dict[str, Any], target: str) -> bool:
    for d in (rec.get("patient") or {}).get("drug") or []:
        if drug_entry_matches(d, target):
            return True
    return False


def record_matches_indication(rec: dict[str, Any], target: str, ind_set: set[str], tier: str) -> bool:
    drugs = (rec.get("patient") or {}).get("drug") or []
    if tier == "report_level_indication":
        has_drug = any(drug_entry_matches(d, target) for d in drugs)
        has_ind = any(norm_ind(d.get("drugindication")) in ind_set for d in drugs)
        return has_drug and has_ind
    if tier == "drug_entry_indication":
        return any(drug_entry_matches(d, target) and norm_ind(d.get("drugindication")) in ind_set for d in drugs)
    if tier == "drug_entry_suspect_char1":
        return any(
            drug_entry_matches(d, target)
            and str(d.get("drugcharacterization", "")).strip() == "1"
            and norm_ind(d.get("drugindication")) in ind_set
            for d in drugs
        )
    raise ValueError(f"Unknown indication tier: {tier}")


def record_has_codrug(rec: dict[str, Any], codrug_tokens: tuple[str, ...]) -> bool:
    for d in (rec.get("patient") or {}).get("drug") or []:
        gen_list = [str(x).upper() for x in ((d.get("openfda") or {}).get("generic_name") or [])]
        blob = " ".join([str(d.get("medicinalproduct") or "").upper()] + gen_list)
        if any(tok in blob for tok in codrug_tokens):
            return True
    return False


def record_matches_endpoint(rec: dict[str, Any], ep: dict[str, Any]) -> bool:
    if ep["mode"] == "death_flag":
        return str(rec.get("seriousnessdeath", "")).strip() == "1"
    pts = {norm_ind(r.get("reactionmeddrapt")) for r in ((rec.get("patient") or {}).get("reaction") or [])}
    return bool(pts & ep["pts"])


def drop_overlap(
    rec_a: list[dict[str, Any]], rec_b: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    ids_a = {str(r["safetyreportid"]) for r in rec_a}
    ids_b = {str(r["safetyreportid"]) for r in rec_b}
    shared = ids_a & ids_b
    out_a = [r for r in rec_a if str(r["safetyreportid"]) not in shared]
    out_b = [r for r in rec_b if str(r["safetyreportid"]) not in shared]
    return out_a, out_b, len(shared)


def age_in_years(rec: dict[str, Any]) -> float | None:
    pat = rec.get("patient") or {}
    raw = str(pat.get("patientonsetage") or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if val < 0 or not math.isfinite(val):
        return None
    unit = str(pat.get("patientonsetageunit") or "").strip().upper()
    if unit in ("801", "YR", ""):
        yr = val
    elif unit in ("800", "DEC"):
        yr = val * 10.0
    elif unit in ("802", "MON"):
        yr = val / 12.0
    elif unit in ("803", "WK"):
        yr = val / 52.1775
    elif unit in ("804", "DY"):
        yr = val / 365.25
    elif unit in ("805", "HR"):
        yr = val / 8766.0
    else:
        return None
    return yr if 0.0 <= yr <= 115.0 else None


def normalize_active_ingredient(drug_entry: dict[str, Any]) -> str:
    """Normalize a FAERS drug entry to a canonical active-ingredient token so
    brand/generic duplicates (e.g., STELARA + USTEKINUMAB or SKYRIZI + RISANKIZUMAB-RZAA)
    are NOT double-counted as >=2 distinct co-drugs."""
    gen_list = [str(x).strip().upper() for x in ((drug_entry.get("openfda") or {}).get("generic_name") or []) if str(x).strip()]
    raw_mp = str(drug_entry.get("medicinalproduct") or "").strip().upper()
    blob = " ".join([raw_mp] + gen_list)
    for canon, toks in DRUGS.items():
        if any(tok in blob for tok in toks):
            return canon
    base = gen_list[0] if gen_list else raw_mp
    if not base:
        return ""
    # Strip trailing biologic 4-letter suffixes (e.g. -RZAA, -AUUB) and dosage/salt noise
    base = re.sub(r"-[A-Z]{4}\b", "", base)
    base = re.sub(r"\b(\d+(?:\.\d+)?\s*(?:MG|MCG|UG|G|ML|IU|%|UNITS?)|SODIUM|POTASSIUM|HYDROCHLORIDE|HCL|CALCIUM|MESYLATE|SULFATE|ACETATE|SUCCINATE|FUMARATE|TARTRATE|CITRATE|MALEATE|PHOSPHATE)\b", "", base)
    base = re.sub(r"[^A-Z0-9\\+ ]+", " ", base)
    base = " ".join(base.split())
    # Collapse common brand aliases for IBD co-medications
    alias_map = {
        "SYNTHROID": "LEVOTHYROXINE", "LEVOXYL": "LEVOTHYROXINE", "EUTHYROX": "LEVOTHYROXINE",
        "TIROSINT": "LEVOTHYROXINE", "UNITHROID": "LEVOTHYROXINE",
        "IMURAN": "AZATHIOPRINE", "PURINETHOL": "MERCAPTOPURINE",
        "RINVOQ": "UPADACITINIB", "XELJANZ": "TOFACITINIB",
        "HUMIRA": "ADALIMUMAB", "REMICADE": "INFLIXIMAB", "ENTYVIO": "VEDOLIZUMAB",
        "LIALDA": "MESALAMINE", "PENTASA": "MESALAMINE", "ASACOL": "MESALAMINE", "APRISO": "MESALAMINE", "MESALAZINE": "MESALAMINE",
        "PRILOSEC": "OMEPRAZOLE", "PROTONIX": "PANTOPRAZOLE", "NEXIUM": "ESOMEPRAZOLE",
        "TYLENOL": "ACETAMINOPHEN", "PARACETAMOL": "ACETAMINOPHEN", "CALONAL": "ACETAMINOPHEN",
    }
    for k, v in alias_map.items():
        if k in base:
            return v
    return base


def count_distinct_active_ingredients(rec: dict[str, Any]) -> int:
    ings = {
        normalize_active_ingredient(d)
        for d in (rec.get("patient") or {}).get("drug") or []
    }
    ings.discard("")
    return len(ings)


def mantel_haenszel_2x2(strata_tables: list[tuple[int, int, int, int]]) -> dict[str, Any]:
    """Exact Mantel-Haenszel pooled OR, Robins-Breslow-Greenland 95% CI, and
    Cochran-Mantel-Haenszel two-sided p-value across k 2x2 strata."""
    valid = []
    for a, b, c, d in strata_tables:
        a, b, c, d = int(a), int(b), int(c), int(d)
        if (a + b) > 0 and (c + d) > 0 and (a + c) > 0 and (b + d) > 0:
            valid.append(np.array([[a, b], [c, d]], dtype=float))
    if not valid:
        return {
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "fisher_p": float("nan"),
            "or_method": "mantel_haenszel_empty",
            "proportion_ratio": float("nan"),
        }
    st = StratifiedTable(valid)
    or_v = float(st.oddsratio_pooled)
    try:
        lo, hi = st.oddsratio_pooled_confint(alpha=0.05)
        lo, hi = float(lo), float(hi)
    except Exception:
        lo, hi = float("nan"), float("nan")
    try:
        p_val = float(st.test_null_odds(correction=True).pvalue)
    except Exception:
        p_val = float("nan")
    def _r(x: float) -> float:
        return round(x, 4) if (x is not None and math.isfinite(x)) else x
    return {
        "or_reported": _r(or_v),
        "ci95_low": _r(lo),
        "ci95_high": _r(hi),
        "fisher_p": p_val,
        "or_method": f"mantel_haenszel_cmh_{len(valid)}strata",
        "proportion_ratio": float("nan"),
    }


def safe_fisher_2x2(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    """Exact two-sided Fisher test + Woolf/exact conditional OR & 95% CI."""
    a, b, c, d = int(a), int(b), int(c), int(d)
    if min(a, b, c, d) < 0 or (a + b) == 0 or (c + d) == 0:
        return {
            "or_reported": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "fisher_p": float("nan"),
            "or_method": "insufficient_denominator",
            "proportion_ratio": float("nan"),
        }
    table = np.array([[a, b], [c, d]], dtype=int)
    _, p_val = stats.fisher_exact(table, alternative="two-sided")
    p_a = a / (a + b)
    p_c = c / (c + d)
    prop_ratio = (p_a / p_c) if p_c > 0 else (float("inf") if p_a > 0 else float("nan"))

    if a > 0 and b > 0 and c > 0 and d > 0:
        or_val = (a * d) / (b * c)
        se = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        ci_lo = math.exp(math.log(or_val) - 1.959963984540054 * se)
        ci_hi = math.exp(math.log(or_val) + 1.959963984540054 * se)
        method = "exact_unadjusted_woolf_ci"
    else:
        res = scipy_odds_ratio(table, kind="conditional")
        ci = res.confidence_interval(confidence_level=0.95)
        or_val = float(res.statistic)
        ci_lo = float(ci.low)
        ci_hi = float(ci.high)
        method = "exact_conditional_mle_zero_cell"

    def _r(x: float) -> float:
        return round(x, 4) if math.isfinite(x) else x

    return {
        "or_reported": _r(or_val),
        "ci95_low": _r(ci_lo),
        "ci95_high": _r(ci_hi),
        "fisher_p": float(p_val),
        "or_method": method,
        "proportion_ratio": _r(prop_ratio),
    }


def run_pairwise_endpoints(
    comparison_id: str,
    stratum_label: str,
    drug_a: str,
    drug_b: str,
    rec_a: list[dict[str, Any]],
    rec_b: list[dict[str, Any]],
    tier: str,
    window: str,
) -> list[dict[str, Any]]:
    na, nb = len(rec_a), len(rec_b)
    rows: list[dict[str, Any]] = []
    for ep in ENDPOINTS:
        ea = sum(1 for r in rec_a if record_matches_endpoint(r, ep))
        eb = sum(1 for r in rec_b if record_matches_endpoint(r, ep))
        st = safe_fisher_2x2(ea, na - ea, eb, nb - eb)
        rows.append(
            {
                "comparison_id": comparison_id,
                "stratum_label": stratum_label,
                "indication_tier": tier,
                "window": window,
                "drug_a": drug_a,
                "drug_b": drug_b,
                "endpoint_id": ep["endpoint_id"],
                "endpoint_label": ep["label"],
                "endpoint_kind": ep["kind"],
                "endpoint_domain": ep["domain"],
                "n_a_events": ea,
                "n_a_total": na,
                "pct_a": round(100.0 * ea / na, 3) if na else float("nan"),
                "n_b_events": eb,
                "n_b_total": nb,
                "pct_b": round(100.0 * eb / nb, 3) if nb else float("nan"),
                "or_reported": st["or_reported"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "fisher_p": st["fisher_p"],
                "or_method": st["or_method"],
                "proportion_ratio": st["proportion_ratio"],
            }
        )
    return rows


def bh_adjust_endpoints(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fdr_bh"] = np.nan
    for (_, _), grp in df.groupby(["comparison_id", "indication_tier"], sort=False):
        mask = grp["fisher_p"].notna() & np.isfinite(grp["fisher_p"].astype(float))
        idx = grp.index[mask]
        if len(idx) > 0:
            _, q, _, _ = multipletests(df.loc[idx, "fisher_p"].astype(float), method="fdr_bh")
            df.loc[idx, "fdr_bh"] = q
    return df


def compute_duration_summary(records: list[dict[str, Any]], drug: str) -> dict[str, Any]:
    """Compute median start-to-stop/receipt duration in days (explicitly not clinical time-to-onset)."""
    days: list[int] = []
    for rec in records:
        rcv = str(rec.get("receivedate") or "")
        for d in (rec.get("patient") or {}).get("drug") or []:
            if not drug_entry_matches(d, drug):
                continue
            sd = str(d.get("drugstartdate") or "")
            ed = str(d.get("drugenddate") or "") or rcv
            if len(sd) == 8 and sd.isdigit() and len(ed) == 8 and ed.isdigit():
                try:
                    d0 = dt.date(int(sd[:4]), int(sd[4:6]), int(sd[6:8]))
                    d1 = dt.date(int(ed[:4]), int(ed[4:6]), int(ed[6:8]))
                    diff = (d1 - d0).days
                    if 0 <= diff <= 3650:
                        days.append(diff)
                        break
                except ValueError:
                    pass
    arr = np.array(days, dtype=float)
    return {
        "n_reports": len(records),
        "n_with_dates": len(days),
        "median_days": round(float(np.median(arr)), 1) if len(arr) else float("nan"),
        "iqr_low_days": round(float(np.percentile(arr, 25)), 1) if len(arr) else float("nan"),
        "iqr_high_days": round(float(np.percentile(arr, 75)), 1) if len(arr) else float("nan"),
    }


def deduplicate_patient_clusters(records: list[dict[str, Any]], ep: dict[str, Any]) -> dict[str, int]:
    """Heuristic union-find clustering on exposed arm to bound residual multi-source duplication."""
    n = len(records)
    if n == 0:
        return {"n_clusters": 0, "a_clusters": 0, "n_collapsed": 0, "max_cluster_size": 0}
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    sigs = []
    for r in records:
        pat = r.get("patient") or {}
        pts = {norm_ind(x.get("reactionmeddrapt")) for x in (pat.get("reaction") or []) if x.get("reactionmeddrapt")}
        sigs.append(
            (
                str(r.get("occurcountry") or "").upper(),
                str(pat.get("patientonsetage") or ""),
                str(pat.get("patientonsetageunit") or ""),
                str(pat.get("patientsex") or ""),
                pts,
                record_matches_endpoint(r, ep),
            )
        )

    by_country: dict[str, list[int]] = {}
    for i, s in enumerate(sigs):
        if s[0]:
            by_country.setdefault(s[0], []).append(i)
    for idxs in by_country.values():
        if len(idxs) > 800:
            sub_b: dict[tuple[str, str], list[int]] = {}
            for i in idxs:
                sub_b.setdefault((sigs[i][1], sigs[i][3]), []).append(i)
            buckets = list(sub_b.values())
        else:
            buckets = [idxs]
        for b in buckets:
            if len(b) > 1500:
                # Further bucket by first reaction PT when demographics are missing in very large strata
                sub2: dict[str, list[int]] = {}
                for i in b:
                    first_pt = min(sigs[i][4]) if sigs[i][4] else ""
                    sub2.setdefault(first_pt, []).append(i)
                sub_buckets = list(sub2.values())
            else:
                sub_buckets = [b]
            for sb in sub_buckets:
                m = len(sb)
                for p1 in range(m):
                    i = sb[p1]
                    _, ai, ui, si, pts_i, _ = sigs[i]
                    for p2 in range(p1 + 1, m):
                        j = sb[p2]
                        _, aj, uj, sj, pts_j, _ = sigs[j]
                        if not pts_i or not pts_j:
                            continue
                        inter = len(pts_i & pts_j)
                        if inter == 0:
                            continue
                        jacc = inter / len(pts_i | pts_j)
                        same_demo = bool(ai and ai == aj and ui == uj and si and si == sj)
                        if (same_demo and (jacc >= 0.40 or inter >= 5)) or (len(pts_i) >= 3 and len(pts_j) >= 3 and jacc >= 0.70):
                            union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)
    a_clust = sum(1 for idxs in clusters.values() if any(sigs[i][5] for i in idxs))
    return {
        "n_clusters": len(clusters),
        "a_clusters": a_clust,
        "n_collapsed": n - len(clusters),
        "max_cluster_size": max(len(v) for v in clusters.values()),
    }


def count_fda_indications(ind_text: str) -> tuple[int, list[str]]:
    """Extract numbered Section 1.x indication headings or fall back to 1 when unnumbered."""
    matches = re.findall(r"\b1\.(\d+)\s+([A-Z][A-Za-z0-9 ,/\-()]{3,90}?)(?=\s+[A-Z][a-z]+|\s*\(|\s*is indicated)", ind_text)
    seen: list[str] = []
    for num, title in matches:
        label = f"1.{num} {title.strip().rstrip('.')}"
        if label not in seen:
            seen.append(label)
    if seen:
        return len(seen), seen
    return (1, ["1 Indications and Usage (single indication)"]) if ind_text.strip() else (0, [])


if __name__ == "__main__":
    print("Shared IL-23/IL-23R FAERS & label engine loaded:", len(DRUGS), "drugs,", len(ENDPOINTS), "endpoints,", len(DDI_SCENARIOS), "DDI scenarios")
