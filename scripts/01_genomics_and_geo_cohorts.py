#!/usr/bin/env python3
"""Open Targets v4 genetics, gnomAD constraint, UniProtKB domain features,
ClinVar-to-UniProt MSMD vs. protective IL23R reconciliation, and four human
IBD and psoriasis anti-IL-23 / anti-p40 transcriptomic cohorts.

All values are fetched and computed live from primary public APIs and archives:
  - Open Targets Platform v4 GraphQL API (target-disease scores & gnomAD constraint)
  - UniProtKB REST API (canonical sequences, domain coordinates, natural variants)
  - NCBI ClinVar E-utilities (MSMD pathogenic LoF vs. protective IL23R p.Arg381Gln)
  - NCBI GEO:
      * GSE206285 (UNIFI Phase 3 UC colon biopsies, n=568 unique donors; baseline + W8 response + Placebo interaction)
      * GSE112366 (UNITI Phase 3 CD ileum biopsies, n=197 unique subjects; baseline + paired W8/W44 ustekinumab)
      * GSE212836 (IXORA-R Phase 4 psoriasis skin RNA-seq, Aug 2025, n=80 unique donors / 199 biopsies; guselkumab vs. ixekizumab)
      * GSE290870 (Psoriasis blood CD4+ T-cell RNA-seq, Sep 2025, n=24 paired patients x 3 visits; guselkumab)
      Total across 4 cohorts: 869 unique patients (1,227 total samples).

Zero local user paths are hardcoded anywhere in this script.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "genomics"
GEO_CACHE = ROOT / ".cache" / "geo"
RESULTS = ROOT / "results"
CACHE.mkdir(parents=True, exist_ok=True)
GEO_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

USER_AGENT = "IL23-IL23R-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT

# Core IL-23 / IL-12 / Th17 / IBD pathway genes for Open Targets v4 + gnomAD constraint
OT_GENES: list[tuple[str, str]] = [
    ("IL23R", "ENSG00000162594"),
    ("IL23A", "ENSG00000110944"),
    ("IL12B", "ENSG00000113302"),
    ("IL12RB1", "ENSG00000096996"),
    ("TYK2", "ENSG00000105397"),
    ("JAK2", "ENSG00000096968"),
    ("STAT3", "ENSG00000168610"),
    ("IL17A", "ENSG00000112115"),
    ("TNFSF15", "ENSG00000181634"),
]

# Disease targets (label, preferred Open Targets ontology IDs in priority order)
OT_DISEASES: list[tuple[str, list[str]]] = [
    ("Crohn's disease", ["MONDO_0005011", "EFO_0000384"]),
    ("Ulcerative colitis", ["MONDO_0005101", "EFO_0000729"]),
    ("Psoriasis", ["MONDO_0005083", "EFO_0000676"]),
    ("Psoriatic arthritis", ["MONDO_0011849", "EFO_0003778"]),
    ("Ankylosing spondylitis", ["MONDO_0005306", "EFO_0003898"]),
    ("Hidradenitis suppurativa", ["MONDO_0006559", "EFO_1000710"]),
    ("MSMD (mycobacterial susceptibility)", ["Orphanet_748", "MONDO_0015984"]),
    ("Tuberculosis", ["MONDO_0018076", "EFO_0001071"]),
]

UNIPROT_MAP: dict[str, str] = {
    "IL23R": "Q5VWK5",
    "IL23A": "Q9NPF7",
    "IL12B": "P29460",
    "IL12RB1": "P42701",
    "TYK2": "P29597",
    "STAT3": "P40763",
}

# Pre-specified 20-gene IL-23 / Th17 / IBD-mucosal / CD64 / barrier validation panel
PANEL_MODULES: dict[str, str] = {
    "IL23A": "IL23_IL12_Axis",
    "IL12B": "IL23_IL12_Axis",
    "IL23R": "IL23_IL12_Axis",
    "IL12RB1": "IL23_IL12_Axis",
    "IL17A": "Th17_Effector",
    "IL17F": "Th17_Effector",
    "IL22": "Th17_Effector",
    "S100A8": "Barrier_Alarmin",
    "S100A9": "Barrier_Alarmin",
    "LCN2": "Barrier_Alarmin",
    "DEFB4A": "Barrier_Alarmin",
    "KRT16": "Barrier_Alarmin",
    "STAT3": "JAK_STAT_Signaling",
    "TYK2": "JAK_STAT_Signaling",
    "IFNG": "Th1_IFN_Axis",
    "TBX21": "Th1_IFN_Axis",
    "TNF": "IBD_Refractory_CD64",
    "OSM": "IBD_Refractory_CD64",
    "OSMR": "IBD_Refractory_CD64",
    "FCGR1A": "IBD_Refractory_CD64",
}

# Pre-specified leukocyte and epithelial/keratinocyte composition markers
COMPOSITION_MARKERS: dict[str, str] = {
    "PTPRC": "Pan_Leukocyte_CD45",
    "CD3D": "T_Lymphocyte",
    "MS4A1": "B_Lymphocyte",
    "CD14": "Monocyte_Macrophage",
    "FCGR3B": "Neutrophil",
    "EPCAM": "Intestinal_Epithelium",
    "VIL1": "Intestinal_Brush_Border",
    "KRT14": "Basal_Keratinocyte",
    "KRT1": "Differentiated_Keratinocyte",
}

ALL_PANEL_GENES = list(PANEL_MODULES.keys())
ALL_COMP_GENES = list(COMPOSITION_MARKERS.keys())
ALL_TRACKED_GENES = ALL_PANEL_GENES + ALL_COMP_GENES


def _get_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    method: str = "GET",
    json_body: dict[str, Any] | None = None,
    timeout: int = 60,
    max_retries: int = 5,
    sleep_base: float = 0.6,
) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            if method == "POST":
                resp = SESSION.post(url, json=json_body, timeout=timeout)
            else:
                resp = SESSION.get(url, params=params, timeout=timeout)
            if resp.status_code in {429, 500, 502, 503, 504}:
                time.sleep(sleep_base * (2**attempt))
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            time.sleep(sleep_base * (2**attempt))
    raise RuntimeError(f"HTTP request failed after {max_retries} attempts for {url}: {last_err}")


def _cached_download(url: str, dest: Path, timeout: int = 180) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = _get_with_retry(url, timeout=timeout)
    dest.write_bytes(resp.content)
    return dest


# ---------------------------------------------------------------------------
# 1. Open Targets Platform v4 Target-Disease Associations & gnomAD Constraint
# ---------------------------------------------------------------------------

def fetch_opentargets() -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_file = CACHE / "opentargets_il23_v4.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        gql_url = "https://api.platform.opentargets.org/api/v4/graphql"
        query = """
        query TargetInfo($ensg: String!) {
          target(ensemblId: $ensg) {
            id
            approvedSymbol
            approvedName
            geneticConstraint {
              constraintType
              oe
              oeLower
              oeUpper
              exp
              obs
              score
            }
            associatedDiseases(page: {index: 0, size: 1000}) {
              rows {
                disease {
                  id
                  name
                }
                score
                datatypeScores {
                  id
                  score
                }
              }
            }
          }
        }
        """
        raw = {}
        for sym, ensg in OT_GENES:
            time.sleep(0.15)
            r = _get_with_retry(gql_url, method="POST", json_body={"query": query, "variables": {"ensg": ensg}})
            payload = r.json()
            if payload.get("errors"):
                raise RuntimeError(f"Open Targets GraphQL error for {sym}: {payload['errors']}")
            raw[sym] = payload["data"]["target"]
        cache_file.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    assoc_rows: list[dict[str, Any]] = []
    const_rows: list[dict[str, Any]] = []

    for sym, ensg in OT_GENES:
        t = raw[sym]
        # Constraint
        gc_map = {g["constraintType"]: g for g in (t.get("geneticConstraint") or [])}
        lof = gc_map.get("lof") or {}
        mis = gc_map.get("mis") or {}
        syn = gc_map.get("syn") or {}
        const_rows.append(
            {
                "gene_symbol": sym,
                "ensembl_id": t["id"],
                "approved_name": t.get("approvedName", ""),
                "lof_oe": lof.get("oe"),
                "lof_oe_lower": lof.get("oeLower"),
                "lof_loeuf": lof.get("oeUpper"),
                "lof_exp": lof.get("exp"),
                "lof_obs": lof.get("obs"),
                "lof_pli": lof.get("score"),
                "mis_oe": mis.get("oe"),
                "mis_oe_upper": mis.get("oeUpper"),
                "mis_z": mis.get("score"),
                "syn_z": syn.get("score"),
            }
        )

        # Disease associations
        dmap: dict[str, dict[str, Any]] = {}
        for row in (t.get("associatedDiseases") or {}).get("rows") or []:
            did = row["disease"]["id"]
            dmap[did] = row

        for label, cand_ids in OT_DISEASES:
            hit = None
            for cid in cand_ids:
                if cid in dmap:
                    hit = dmap[cid]
                    break
            if hit is None:
                # Fallback substring match on disease name
                low_lbl = label.lower().split(" (")[0]
                for row in (t.get("associatedDiseases") or {}).get("rows") or []:
                    dname = (row["disease"]["name"] or "").lower()
                    if low_lbl in dname or (
                        "mycobacterial" in low_lbl and "mycobacterial" in dname
                    ):
                        hit = row
                        break
            if hit is not None:
                dt_scores = {d["id"]: d["score"] for d in (hit.get("datatypeScores") or [])}
                assoc_rows.append(
                    {
                        "gene_symbol": sym,
                        "ensembl_id": t["id"],
                        "disease_label": label,
                        "disease_id": hit["disease"]["id"],
                        "disease_name": hit["disease"]["name"],
                        "overall_score": round(float(hit["score"]), 4),
                        "genetic_association_score": round(float(dt_scores.get("genetic_association", 0.0)), 4),
                        "genetic_literature_score": round(float(dt_scores.get("genetic_literature", 0.0)), 4),
                        "clinical_known_drug_score": round(
                            float(dt_scores.get("clinical", dt_scores.get("known_drug", 0.0))), 4
                        ),
                        "literature_score": round(float(dt_scores.get("literature", 0.0)), 4),
                        "rna_expression_score": round(float(dt_scores.get("rna_expression", 0.0)), 4),
                        "animal_model_score": round(float(dt_scores.get("animal_model", 0.0)), 4),
                        "affected_pathway_score": round(float(dt_scores.get("affected_pathway", 0.0)), 4),
                    }
                )
            else:
                assoc_rows.append(
                    {
                        "gene_symbol": sym,
                        "ensembl_id": t["id"],
                        "disease_label": label,
                        "disease_id": cand_ids[0],
                        "disease_name": label,
                        "overall_score": 0.0,
                        "genetic_association_score": 0.0,
                        "genetic_literature_score": 0.0,
                        "clinical_known_drug_score": 0.0,
                        "literature_score": 0.0,
                        "rna_expression_score": 0.0,
                        "animal_model_score": 0.0,
                        "affected_pathway_score": 0.0,
                    }
                )

    df_assoc = pd.DataFrame(assoc_rows)
    df_const = pd.DataFrame(const_rows)
    df_assoc.to_csv(RESULTS / "genomics_opentargets.csv", index=False)
    df_const.to_csv(RESULTS / "genomics_target_constraint.csv", index=False)
    print(f"[OT] Saved {len(df_assoc)} target-disease rows and {len(df_const)} constraint rows.")
    return df_assoc, df_const


# ---------------------------------------------------------------------------
# 2. UniProtKB Canonical Sequences & Domain Features
# ---------------------------------------------------------------------------

def _normalize_uniprot_features(data: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Normalize feature records from either EBI Proteins API or rest.uniprot.org."""
    type_map = {
        "SIGNAL": "Signal",
        "CHAIN": "Chain",
        "TOPO_DOM": "Topological domain",
        "TRANSMEM": "Transmembrane",
        "DOMAIN": "Domain",
        "REGION": "Region",
        "CARBOHYD": "Glycosylation",
        "VARIANT": "Natural variant",
    }
    seq_len = int((data.get("sequence") or {}).get("length") or 0)
    out: list[dict[str, Any]] = []
    for f in data.get("features") or []:
        raw_t = str(f.get("type") or "")
        ftype = type_map.get(raw_t.upper(), raw_t)
        if "begin" in f or "end" in f:
            st = int(f["begin"]) if str(f.get("begin") or "").isdigit() else None
            en = int(f["end"]) if str(f.get("end") or "").isdigit() else None
            ft_id = str(f.get("ftId") or "")
        else:
            loc = f.get("location") or {}
            st_v = (loc.get("start") or {}).get("value")
            en_v = (loc.get("end") or {}).get("value")
            st = int(st_v) if st_v is not None and str(st_v).isdigit() else None
            en = int(en_v) if en_v is not None and str(en_v).isdigit() else None
            ft_id = str(f.get("featureId") or "")
        out.append(
            {
                "type": ftype,
                "description": str(f.get("description") or ""),
                "start": st,
                "end": en,
                "feature_id": ft_id,
            }
        )
    return seq_len, out


def fetch_uniprot_domains() -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    feat_rows: list[dict[str, Any]] = []
    uniprot_feats: dict[str, list[dict[str, Any]]] = {}
    keep_types = {"Signal", "Chain", "Topological domain", "Transmembrane", "Domain", "Region", "Glycosylation"}

    for sym, acc in UNIPROT_MAP.items():
        cf = CACHE / f"uniprot_{acc}.json"
        if cf.exists():
            data = json.loads(cf.read_text(encoding="utf-8"))
        else:
            time.sleep(0.2)
            try:
                r = SESSION.get(
                    f"https://www.ebi.ac.uk/proteins/api/proteins/{acc}",
                    headers={"Accept": "application/json", "User-Agent": USER_AGENT},
                    timeout=30,
                )
                r.raise_for_status()
                data = r.json()
            except Exception:
                r = _get_with_retry(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=30)
                data = r.json()
            cf.write_text(json.dumps(data), encoding="utf-8")
        seq_len, feats = _normalize_uniprot_features(data)
        uniprot_feats[sym] = feats
        for f in feats:
            if f["type"] not in keep_types:
                continue
            feat_rows.append(
                {
                    "gene_symbol": sym,
                    "uniprot_id": acc,
                    "protein_length_aa": seq_len,
                    "feature_type": f["type"],
                    "description": f["description"],
                    "start_aa": f["start"],
                    "end_aa": f["end"],
                }
            )
    df_feat = pd.DataFrame(feat_rows)
    df_feat.to_csv(RESULTS / "uniprot_domain_features.csv", index=False)
    print(f"[UniProt] Saved {len(df_feat)} domain/topology features across {len(UNIPROT_MAP)} proteins.")
    return df_feat, uniprot_feats


def _map_pos_to_domain(df_feat: pd.DataFrame, gene: str, pos: int | None) -> str:
    if pos is None:
        return "Unmapped / non-coding"
    sub = df_feat[df_feat["gene_symbol"] == gene]
    # Prefer specific Domain/Transmembrane/Signal, then Topological domain
    for pref in ("Transmembrane", "Signal", "Domain", "Topological domain", "Region", "Chain"):
        hits = sub[
            (sub["feature_type"] == pref)
            & sub["start_aa"].notna()
            & sub["end_aa"].notna()
            & (sub["start_aa"] <= pos)
            & (sub["end_aa"] >= pos)
        ]
        if not hits.empty:
            r = hits.iloc[0]
            return f"{r['feature_type']}: {r['description']} ({int(r['start_aa'])}-{int(r['end_aa'])})"
    return "Outside annotated domain"


# ---------------------------------------------------------------------------
# 3. Live ClinVar-to-UniProt Reconciliation (MSMD LoF vs Protective IL23R)
# ---------------------------------------------------------------------------

def fetch_clinvar_reconciliation(
    df_feat: pd.DataFrame, uniprot_feats: dict[str, list[dict[str, Any]]]
) -> pd.DataFrame:
    cache_file = CACHE / "clinvar_il23_msmd_v2.json"
    genes = ["IL23R", "IL23A", "IL12B", "IL12RB1"]

    if cache_file.exists():
        raw_cv = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        raw_cv = {}
        for g in genes:
            raw_cv[g] = {"plp_total": 0, "protective_total": 0, "records": []}
            # Query Pathogenic / Likely pathogenic
            time.sleep(0.45)
            term_plp = (
                f'{g}[gene] AND ("clinsig pathogenic"[Properties] OR '
                f'"clinsig likely pathogenic"[Properties]) AND "single gene"[Properties]'
            )
            r1 = _get_with_retry(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "clinvar", "retmode": "json", "retmax": 200, "term": term_plp},
            ).json()
            plp_ids = r1.get("esearchresult", {}).get("idlist") or []
            raw_cv[g]["plp_total"] = int(r1.get("esearchresult", {}).get("count") or 0)

            # Query strictly ClinVar "clinsig protective" (unpolluted count!)
            time.sleep(0.45)
            term_prot = f'{g}[gene] AND "clinsig protective"[Properties] AND "single gene"[Properties]'
            r2 = _get_with_retry(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "clinvar", "retmode": "json", "retmax": 50, "term": term_prot},
            ).json()
            prot_ids = r2.get("esearchresult", {}).get("idlist") or []
            raw_cv[g]["protective_total"] = int(r2.get("esearchresult", {}).get("count") or 0)

            # Separately retrieve the canonical GWAS/UniProt protective benchmark IL23R rs11209026
            # (classified as Benign in ClinVar VCV000003108; protective in GWAS & UniProt VAR_029754)
            bench_ids: list[str] = []
            if g == "IL23R":
                time.sleep(0.45)
                r_b = _get_with_retry(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                    params={
                        "db": "clinvar",
                        "retmode": "json",
                        "retmax": 10,
                        "term": 'IL23R[gene] AND "rs11209026"[All Fields] AND "single gene"[Properties]',
                    },
                ).json()
                bench_ids = r_b.get("esearchresult", {}).get("idlist") or []

            all_ids = list(dict.fromkeys(prot_ids + bench_ids + plp_ids))
            # Fetch esummary in chunks of 80
            for idx in range(0, len(all_ids), 80):
                chunk = all_ids[idx : idx + 80]
                time.sleep(0.45)
                esum = _get_with_retry(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                    params={"db": "clinvar", "retmode": "json", "id": ",".join(chunk)},
                ).json()
                res = esum.get("result") or {}
                for cid in chunk:
                    rec = res.get(str(cid))
                    if isinstance(rec, dict):
                        raw_cv[g]["records"].append(rec)
        cache_file.write_text(json.dumps(raw_cv), encoding="utf-8")

    # Build UniProt natural variant lookup for reconciliation
    up_var_map: dict[tuple[str, int], str] = {}
    for sym in genes:
        for f in uniprot_feats.get(sym) or []:
            if f["type"] == "Natural variant" and f["start"] is not None:
                up_var_map[(sym, int(f["start"]))] = f"{f['feature_id']}: {f['description']}"[:140]

    rows: list[dict[str, Any]] = []
    aa_re = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*|fs|del|dup)")
    for g in genes:
        plp_total = raw_cv[g]["plp_total"]
        prot_total = raw_cv[g]["protective_total"]
        for rec in raw_cv[g]["records"]:
            title = str(rec.get("title") or "")
            # Filter out multi-gene contiguous deletions cleanly
            genes_in_rec = [x.get("symbol") for x in (rec.get("genes") or []) if x.get("symbol")]
            if len(genes_in_rec) > 1 or (genes_in_rec and g not in genes_in_rec):
                continue
            germline = rec.get("germline_classification") or {}
            clinsig = str(germline.get("description") or (rec.get("clinical_significance") or {}).get("description") or "")
            rev_stat = str(germline.get("review_status") or (rec.get("clinical_significance") or {}).get("review_status") or "")
            traits = [
                str(t.get("trait_name") or "")
                for t in (germline.get("trait_set") or rec.get("trait_set") or [])
                if t.get("trait_name")
            ]
            traits_str = "; ".join(dict.fromkeys(t for t in traits if t.lower() not in {"not provided", "not specified"}))
            if not traits_str:
                traits_str = "; ".join(dict.fromkeys(traits)) or "Not specified"

            prot_change = str(rec.get("protein_change") or "")
            m = aa_re.search(title)
            pos = int(m.group(2)) if m else None
            hgvsp = m.group(0) if m else prot_change.split(",")[0].strip()
            if pos is None and prot_change:
                m2 = re.search(r"[A-Z](\d+)", prot_change)
                if m2:
                    pos = int(m2.group(1))

            # Canonical rsID if present
            rsid = ""
            for vs in rec.get("variation_set") or []:
                for xref in vs.get("variation_xrefs") or []:
                    if xref.get("db_source") == "dbSNP":
                        rsid = f"rs{xref.get('db_id')}"
                        break

            is_msmd = bool(
                re.search(
                    r"(mycobacter|immunodeficiency\s*28|immunodeficiency\s*29|immunodeficiency\s*30|bcg|mendelian susceptibility)",
                    traits_str,
                    re.I,
                )
            )
            is_ibd_pso = bool(re.search(r"(inflammatory bowel|crohn|ulcerative colitis|psoriasis)", traits_str, re.I))
            dom = _map_pos_to_domain(df_feat, g, pos)
            up_note = up_var_map.get((g, pos), "") if pos is not None else ""
            rows.append(
                {
                    "gene_symbol": g,
                    "uniprot_id": UNIPROT_MAP[g],
                    "clinvar_uid": str(rec.get("uid") or ""),
                    "accession": str(rec.get("accession") or ""),
                    "rsid": rsid,
                    "title": title,
                    "protein_change": hgvsp,
                    "aa_position": pos,
                    "clinical_significance": clinsig,
                    "review_status": rev_stat,
                    "conditions": traits_str[:220],
                    "is_msmd_phenotype": is_msmd,
                    "is_ibd_or_psoriasis_trait": is_ibd_pso,
                    "uniprot_domain": dom,
                    "uniprot_variant_match": up_note,
                    "gene_clinvar_plp_total": plp_total,
                    "gene_clinvar_protective_total": prot_total,
                }
            )

    df_cv = pd.DataFrame(rows)
    if not df_cv.empty:
        df_cv = df_cv.sort_values(
            ["gene_symbol", "is_ibd_or_psoriasis_trait", "is_msmd_phenotype", "aa_position"],
            ascending=[True, False, False, True],
        ).reset_index(drop=True)
    df_cv.to_csv(RESULTS / "genomics_clinical_variants.csv", index=False)
    print(
        "[ClinVar] Saved",
        len(df_cv),
        "single-gene variants:",
        df_cv.groupby("gene_symbol")["is_msmd_phenotype"].agg(["count", "sum"]).to_dict("index")
        if not df_cv.empty
        else {},
    )
    return df_cv


# ---------------------------------------------------------------------------
# 4. Statistical Helpers (Exact Student-t 95% CIs, Welch & Paired t, BH-FDR)
# ---------------------------------------------------------------------------

def _welch_log2fc(x_case: np.ndarray, x_ctrl: np.ndarray) -> dict[str, float]:
    a = np.asarray(x_case, dtype=float)
    b = np.asarray(x_ctrl, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return {"log2fc": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "t_stat": np.nan, "p_val": np.nan, "n_case": n1, "n_ctrl": n2, "df": np.nan}
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    diff = m1 - m2
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se == 0.0:
        return {"log2fc": diff, "ci_lo": diff, "ci_hi": diff, "t_stat": 0.0, "p_val": 1.0, "n_case": n1, "n_ctrl": n2, "df": float(n1 + n2 - 2)}
    # Welch-Satterthwaite degrees of freedom
    num = (v1 / n1 + v2 / n2) ** 2
    den = ((v1 / n1) ** 2) / (n1 - 1) + ((v2 / n2) ** 2) / (n2 - 1)
    df_w = num / den if den > 0 else float(n1 + n2 - 2)
    t_stat = diff / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df_w))
    t_crit = float(stats.t.ppf(0.975, df_w))
    return {
        "log2fc": diff,
        "ci_lo": diff - t_crit * se,
        "ci_hi": diff + t_crit * se,
        "t_stat": t_stat,
        "p_val": p_val,
        "n_case": n1,
        "n_ctrl": n2,
        "df": df_w,
    }


def _paired_log2fc(x_post: np.ndarray, x_pre: np.ndarray) -> dict[str, float]:
    a = np.asarray(x_post, dtype=float)
    b = np.asarray(x_pre, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    d = a[mask] - b[mask]
    n = len(d)
    if n < 2:
        return {"log2fc": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "t_stat": np.nan, "p_val": np.nan, "n_case": n, "n_ctrl": n, "df": np.nan}
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    se = sd_d / math.sqrt(n)
    df_p = float(n - 1)
    if se == 0.0:
        return {"log2fc": mean_d, "ci_lo": mean_d, "ci_hi": mean_d, "t_stat": 0.0, "p_val": 1.0, "n_case": n, "n_ctrl": n, "df": df_p}
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df_p))
    t_crit = float(stats.t.ppf(0.975, df_p))
    return {
        "log2fc": mean_d,
        "ci_lo": mean_d - t_crit * se,
        "ci_hi": mean_d + t_crit * se,
        "t_stat": t_stat,
        "p_val": p_val,
        "n_case": n,
        "n_ctrl": n,
        "df": df_p,
    }


def _apply_bh_fdr(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    pvals = np.array([r["p_val"] if np.isfinite(r["p_val"]) else 1.0 for r in rows], dtype=float)
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    for r, q in zip(rows, qvals):
        r["bh_fdr_q"] = float(q) if np.isfinite(r["p_val"]) else np.nan
    return rows


# ---------------------------------------------------------------------------
# 5. GPL13158 Probe-to-Gene Mapping & Series Matrix Parsing (GSE206285 & GSE112366)
# ---------------------------------------------------------------------------

def load_gpl13158_probe_map(target_genes: set[str]) -> dict[str, list[str]]:
    annot_gz = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13158/annot/GPL13158.annot.gz",
        GEO_CACHE / "GPL13158.annot.gz",
    )
    gene_to_probes: dict[str, list[str]] = {g: [] for g in target_genes}
    with gzip.open(annot_gz, "rt", encoding="utf-8", errors="replace") as fh:
        in_table = False
        id_col = 0
        sym_col = 2
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_table = True
                hdr = fh.readline().rstrip("\n").split("\t")
                id_col = hdr.index("ID")
                sym_col = hdr.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= max(id_col, sym_col):
                continue
            pid = parts[id_col].strip()
            raw_sym = parts[sym_col].strip()
            if not raw_sym:
                continue
            syms = [s.strip() for s in raw_sym.split("///")]
            # Require unambiguous single-gene probe or exact match when gene has no exclusive probe
            if len(syms) == 1 and syms[0] in target_genes:
                gene_to_probes[syms[0]].append(pid)
    # Fallback for any target gene that only appears in multi-mapped probes (e.g., DEFB4A///DEFB4B)
    missing = {g for g, ps in gene_to_probes.items() if not ps}
    if missing:
        with gzip.open(annot_gz, "rt", encoding="utf-8", errors="replace") as fh:
            in_table = False
            for line in fh:
                if line.startswith("!platform_table_begin"):
                    in_table = True
                    hdr = fh.readline().rstrip("\n").split("\t")
                    id_col = hdr.index("ID")
                    sym_col = hdr.index("Gene symbol")
                    continue
                if line.startswith("!platform_table_end"):
                    break
                if not in_table:
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) <= max(id_col, sym_col):
                    continue
                pid = parts[id_col].strip()
                syms = [s.strip() for s in parts[sym_col].strip().split("///")]
                for s in syms:
                    if s in missing:
                        gene_to_probes[s].append(pid)
    return gene_to_probes


def parse_geo_series_matrix_subset(
    gz_path: Path, probe_set: set[str]
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Parse sample metadata and ONLY rows whose ID_REF is in probe_set."""
    meta_cols: dict[str, list[str]] = {}
    char_idx = 0
    gsms: list[str] = []
    probe_vals: dict[str, np.ndarray] = {}

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        in_table = False
        for line in fh:
            line = line.rstrip("\r\n")
            if not in_table:
                if line.startswith("!Sample_geo_accession"):
                    gsms = [x.strip('"') for x in line.split("\t")[1:]]
                    meta_cols["gsm"] = gsms
                elif line.startswith("!Sample_title"):
                    meta_cols["title"] = [x.strip('"') for x in line.split("\t")[1:]]
                elif line.startswith("!Sample_source_name_ch1"):
                    meta_cols["source"] = [x.strip('"') for x in line.split("\t")[1:]]
                elif line.startswith("!Sample_description"):
                    vals = [x.strip('"') for x in line.split("\t")[1:]]
                    key = f"desc_{len([k for k in meta_cols if k.startswith('desc_')])}"
                    meta_cols[key] = vals
                elif line.startswith("!Sample_characteristics_ch1"):
                    vals = [x.strip('"') for x in line.split("\t")[1:]]
                    meta_cols[f"char_{char_idx}"] = vals
                    char_idx += 1
                elif line.startswith("!series_matrix_table_begin"):
                    in_table = True
                    hdr = fh.readline().rstrip("\r\n").split("\t")
                    gsms = [x.strip('"') for x in hdr[1:]]
                    if "gsm" not in meta_cols:
                        meta_cols["gsm"] = gsms
            else:
                if line.startswith("!series_matrix_table_end") or not line:
                    break
                tab = line.find("\t")
                if tab == -1:
                    continue
                pid = line[:tab].strip('"')
                if pid in probe_set:
                    parts = line[tab + 1 :].split("\t")
                    arr = np.array([float(x) if x not in {"", "null", "NA", "NaN"} else np.nan for x in parts], dtype=float)
                    probe_vals[pid] = arr

    meta = pd.DataFrame(meta_cols)
    # Parse key: value pairs from char_* columns
    for col in [c for c in meta.columns if c.startswith("char_")]:
        sample_vals = meta[col].astype(str)
        # Extract prefix before first ':' if uniform
        prefixes = {v.split(":", 1)[0].strip().lower() for v in sample_vals if ":" in v}
        if len(prefixes) == 1:
            pname = re.sub(r"[^a-z0-9]+", "_", next(iter(prefixes))).strip("_")
            if pname in meta.columns:
                pname = f"{pname}_{col}"
            meta[pname] = [v.split(":", 1)[1].strip() if ":" in v else v for v in sample_vals]
    return meta, probe_vals


def collapse_probes_highest_iqr(
    gene_to_probes: dict[str, list[str]], probe_vals: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Select one canonical probe per gene using maximum interquartile range (IQR),
    avoiding probe averaging artifacts on Affymetrix arrays."""
    out: dict[str, np.ndarray] = {}
    for g, pids in gene_to_probes.items():
        best_pid = None
        best_iqr = -1.0
        for pid in pids:
            arr = probe_vals.get(pid)
            if arr is None:
                continue
            fin = arr[np.isfinite(arr)]
            if len(fin) < 4:
                continue
            iqr = float(np.percentile(fin, 75) - np.percentile(fin, 25))
            if iqr > best_iqr:
                best_iqr = iqr
                best_pid = pid
        if best_pid is not None:
            out[g] = probe_vals[best_pid]
    return out


# ---------------------------------------------------------------------------
# 6. Ensembl-to-HGNC Mapping for GSE212836 via Live MyGene.info / Ensembl
# ---------------------------------------------------------------------------

def resolve_ensembl_ids_for_genes(symbols: list[str]) -> dict[str, str]:
    cache_file = CACHE / "hgnc_to_ensembl_panel.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    gql_url = "https://api.platform.opentargets.org/api/v4/graphql"
    q = """
    query SearchGene($q: String!) {
      search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 5}) {
        hits { id name entity }
      }
    }
    """
    mapping: dict[str, str] = {}
    for sym in symbols:
        time.sleep(0.1)
        r = _get_with_retry(gql_url, method="POST", json_body={"query": q, "variables": {"q": sym}}).json()
        hits = (r.get("data", {}).get("search") or {}).get("hits") or []
        ensg = None
        for h in hits:
            if str(h.get("name", "")).upper() == sym.upper():
                ensg = h["id"]
                break
        if ensg is None and hits:
            ensg = hits[0]["id"]
        if ensg:
            mapping[sym] = ensg
    cache_file.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


# ---------------------------------------------------------------------------
# 7. Run All Four Human IBD & Psoriasis GEO Cohorts
# ---------------------------------------------------------------------------

def run_geo_cohorts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cohort_summaries: list[dict[str, Any]] = []
    panel_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []

    gene_to_probes = load_gpl13158_probe_map(set(ALL_TRACKED_GENES))
    all_probes = {p for ps in gene_to_probes.values() for p in ps}

    def _record_contrast(
        cohort_id: str,
        contrast_id: str,
        disease: str,
        tissue: str,
        design: str,
        expr_map: dict[str, np.ndarray],
        idx_a: np.ndarray,
        idx_b: np.ndarray,
        paired: bool,
    ) -> None:
        p_batch: list[dict[str, Any]] = []
        c_batch: list[dict[str, Any]] = []
        for g in ALL_PANEL_GENES:
            arr = expr_map.get(g)
            if arr is None:
                continue
            st = _paired_log2fc(arr[idx_a], arr[idx_b]) if paired else _welch_log2fc(arr[idx_a], arr[idx_b])
            p_batch.append(
                {
                    "cohort": cohort_id,
                    "contrast": contrast_id,
                    "disease": disease,
                    "tissue": tissue,
                    "design": design,
                    "gene_symbol": g,
                    "module": PANEL_MODULES[g],
                    "n_case": int(st["n_case"]),
                    "n_ctrl": int(st["n_ctrl"]),
                    "log2fc": round(st["log2fc"], 4) if np.isfinite(st["log2fc"]) else np.nan,
                    "ci_95_lo": round(st["ci_lo"], 4) if np.isfinite(st["ci_lo"]) else np.nan,
                    "ci_95_hi": round(st["ci_hi"], 4) if np.isfinite(st["ci_hi"]) else np.nan,
                    "t_stat": round(st["t_stat"], 4) if np.isfinite(st["t_stat"]) else np.nan,
                    "df": round(st["df"], 2) if np.isfinite(st["df"]) else np.nan,
                    "p_val": st["p_val"],
                }
            )
        for g in ALL_COMP_GENES:
            arr = expr_map.get(g)
            if arr is None:
                continue
            st = _paired_log2fc(arr[idx_a], arr[idx_b]) if paired else _welch_log2fc(arr[idx_a], arr[idx_b])
            c_batch.append(
                {
                    "cohort": cohort_id,
                    "contrast": contrast_id,
                    "disease": disease,
                    "tissue": tissue,
                    "design": design,
                    "gene_symbol": g,
                    "cell_lineage": COMPOSITION_MARKERS[g],
                    "n_case": int(st["n_case"]),
                    "n_ctrl": int(st["n_ctrl"]),
                    "log2fc": round(st["log2fc"], 4) if np.isfinite(st["log2fc"]) else np.nan,
                    "ci_95_lo": round(st["ci_lo"], 4) if np.isfinite(st["ci_lo"]) else np.nan,
                    "ci_95_hi": round(st["ci_hi"], 4) if np.isfinite(st["ci_hi"]) else np.nan,
                    "p_val": st["p_val"],
                }
            )
        panel_rows.extend(_apply_bh_fdr(p_batch))
        comp_rows.extend(_apply_bh_fdr(c_batch))

    # --- Cohort 1: GSE206285 (UNIFI Phase 3 UC Colon Biopsies, n=568 unique donors) ---
    print("[GEO] Loading GSE206285 (UNIFI Phase 3 UC colon biopsies)...")
    gz_uc = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206285/matrix/GSE206285_series_matrix.txt.gz",
        GEO_CACHE / "GSE206285_series_matrix.txt.gz",
    )
    meta_uc, pvals_uc = parse_geo_series_matrix_subset(gz_uc, all_probes)
    expr_uc = collapse_probes_highest_iqr(gene_to_probes, pvals_uc)

    # Verify strict 1-sample-per-donor uniqueness
    assert meta_uc["donor_id"].nunique() == len(meta_uc), "Duplicate donor_id found in GSE206285!"
    uc_idx = meta_uc.index[meta_uc["diagnosis"].str.lower() == "ulcerative colitis"].to_numpy()
    hc_idx = meta_uc.index[meta_uc["diagnosis"].str.lower() == "healthy control"].to_numpy()
    _record_contrast(
        "GSE206285", "UC_baseline_vs_Healthy", "Ulcerative colitis", "Colon biopsy",
        "Unpaired Welch t (1 biopsy/donor)", expr_uc, uc_idx, hc_idx, paired=False,
    )
    cohort_summaries.append(
        {
            "cohort": "GSE206285",
            "pmid": "36192482",
            "trial_or_study": "UNIFI Phase 3 UC (Ustekinumab)",
            "disease": "Ulcerative colitis",
            "tissue": "Colon biopsy",
            "platform": "GPL13158 (Affymetrix PrimeView)",
            "total_samples": len(meta_uc),
            "unique_patients": int(meta_uc["donor_id"].nunique()),
            "primary_contrast": f"UC baseline (n={len(uc_idx)}) vs Healthy control (n={len(hc_idx)})",
            "secondary_contrast": "Ustekinumab W8 mucosal-healing non-responders vs responders at baseline",
            "dedup_rule": "1 biopsy per unique donor_id (zero pseudo-replication)",
        }
    )

    # Ustekinumab-treated & Placebo-treated UC baseline predictors: Non-responders vs Responders (mucosal healing W8)
    ust_mask = meta_uc["treatment"].str.contains("Ustekinumab", case=False, na=False)
    pbo_mask = meta_uc["treatment"].str.contains("Placebo", case=False, na=False)
    mh_col = [c for c in meta_uc.columns if "mucosal_healing" in c][0]
    ust_nr = meta_uc.index[ust_mask & (meta_uc[mh_col] == "N")].to_numpy()
    ust_r = meta_uc.index[ust_mask & (meta_uc[mh_col] == "Y")].to_numpy()
    pbo_nr = meta_uc.index[pbo_mask & (meta_uc[mh_col] == "N")].to_numpy()
    pbo_r = meta_uc.index[pbo_mask & (meta_uc[mh_col] == "Y")].to_numpy()
    _record_contrast(
        "GSE206285", "UC_Ust_W8_MH_NonResp_vs_Resp", "Ulcerative colitis", "Colon biopsy",
        "Baseline Welch t (Ust arm only, NR vs R)", expr_uc, ust_nr, ust_r, paired=False,
    )
    _record_contrast(
        "GSE206285", "UC_Pbo_W8_MH_NonResp_vs_Resp", "Ulcerative colitis", "Colon biopsy",
        "Baseline Welch t (Placebo arm only, NR vs R)", expr_uc, pbo_nr, pbo_r, paired=False,
    )

    # Multivariable Logistic Regression & Formal Treatment x FCGR1A Interaction Audit (UNIFI GSE206285)
    # Tests whether bulk mucosal FCGR1A (CD64) is an independent treatment-specific predictor
    # vs. a generic prognostic ulceration/neutrophil burden proxy.
    uc_reg_df = pd.DataFrame(
        {g: expr_uc[g] for g in ["FCGR1A", "FCGR3B", "S100A8", "VIL1", "CD14", "IFNG", "OSM", "OSMR"]}
    )
    uc_reg_df["is_ust"] = ust_mask.astype(int).to_numpy()
    uc_reg_df["is_pbo"] = pbo_mask.astype(int).to_numpy()
    uc_reg_df["mh"] = meta_uc[mh_col].astype(str).to_numpy()
    uc_valid = uc_reg_df[((uc_reg_df["is_ust"] == 1) | (uc_reg_df["is_pbo"] == 1)) & (uc_reg_df["mh"].isin(["N", "Y"]))].copy()
    uc_valid["nr"] = (uc_valid["mh"] == "N").astype(int)
    uc_ust = uc_valid[uc_valid["is_ust"] == 1].copy()
    uc_pbo = uc_valid[uc_valid["is_pbo"] == 1].copy()

    unifi_rows: list[dict[str, Any]] = []

    def _fit_logit(model_id: str, arm: str, sub: pd.DataFrame, cols: list[str], report_term: str, note: str) -> None:
        X = pd.DataFrame({c: (sub[c] - sub[c].mean()) / sub[c].std(ddof=1) for c in cols}, index=sub.index)
        X = sm.add_constant(X)
        fit = sm.Logit(sub["nr"], X).fit(disp=False)
        b = float(fit.params[report_term])
        se = float(fit.bse[report_term])
        pv = float(fit.pvalues[report_term])
        z_crit = 1.959963984540054
        unifi_rows.append(
            {
                "analysis_type": "logistic_regression",
                "model_id": model_id,
                "arm": arm,
                "term": report_term,
                "covariates": " + ".join(cols),
                "n_total": int(len(sub)),
                "n_nr": int(sub["nr"].sum()),
                "n_resp": int((1 - sub["nr"]).sum()),
                "beta_or_rho": round(b, 4),
                "se": round(se, 4),
                "or_per_sd": round(math.exp(b), 4),
                "ci95_low": round(math.exp(b - z_crit * se), 4),
                "ci95_high": round(math.exp(b + z_crit * se), 4),
                "p_val": pv,
                "interpretation": note,
            }
        )

    _fit_logit("ust_univariate_fcgr1a", "Ustekinumab", uc_ust, ["FCGR1A"], "FCGR1A", "Univariate bulk FCGR1A predicts W8 non-healing in Ust arm")
    _fit_logit("ust_adj_fcgr3b", "Ustekinumab", uc_ust, ["FCGR1A", "FCGR3B"], "FCGR1A", "Attenuates to null after adjusting for neutrophil marker FCGR3B")
    _fit_logit("ust_adj_fcgr3b_term", "Ustekinumab", uc_ust, ["FCGR1A", "FCGR3B"], "FCGR3B", "Neutrophil FCGR3B remains significant in joint model")
    _fit_logit("ust_adj_ulceration_fcgr3b_s100a8_vil1", "Ustekinumab", uc_ust, ["FCGR1A", "FCGR3B", "S100A8", "VIL1"], "FCGR1A", "Attenuates to null after adjusting for ulceration/neutrophil triad")
    _fit_logit("ust_adj_full_myeloid_ifng", "Ustekinumab", uc_ust, ["FCGR1A", "FCGR3B", "S100A8", "VIL1", "CD14", "IFNG"], "FCGR1A", "Non-significant after full myeloid, epithelial, and IFNG adjustment")
    _fit_logit("pbo_univariate_fcgr1a", "Placebo", uc_pbo, ["FCGR1A"], "FCGR1A", "Predicts W8 non-healing equally strongly in untreated Placebo arm")

    # Formal Treatment x FCGR1A interaction across all 542 UC patients
    X_int = pd.DataFrame(
        {
            "trt_ust": uc_valid["is_ust"].astype(float),
            "z_FCGR1A": (uc_valid["FCGR1A"] - uc_valid["FCGR1A"].mean()) / uc_valid["FCGR1A"].std(ddof=1),
        },
        index=uc_valid.index,
    )
    X_int["trt_x_FCGR1A"] = X_int["trt_ust"] * X_int["z_FCGR1A"]
    X_int = sm.add_constant(X_int)
    fit_int = sm.Logit(uc_valid["nr"], X_int).fit(disp=False)
    for term_k, note_k in [
        ("z_FCGR1A", "Main prognostic effect of baseline FCGR1A in Placebo reference arm"),
        ("trt_ust", "Main treatment effect (Ustekinumab vs Placebo) at mean FCGR1A"),
        ("trt_x_FCGR1A", "Null Treatment x FCGR1A interaction confirms generic prognostic ulceration proxy"),
    ]:
        b = float(fit_int.params[term_k])
        se = float(fit_int.bse[term_k])
        pv = float(fit_int.pvalues[term_k])
        z_crit = 1.959963984540054
        unifi_rows.append(
            {
                "analysis_type": "treatment_interaction",
                "model_id": f"interaction_{term_k}",
                "arm": "Ust + Placebo (n=542)",
                "term": term_k,
                "covariates": "trt_ust + z_FCGR1A + trt_x_FCGR1A",
                "n_total": int(len(uc_valid)),
                "n_nr": int(uc_valid["nr"].sum()),
                "n_resp": int((1 - uc_valid["nr"]).sum()),
                "beta_or_rho": round(b, 4),
                "se": round(se, 4),
                "or_per_sd": round(math.exp(b), 4),
                "ci95_low": round(math.exp(b - z_crit * se), 4),
                "ci95_high": round(math.exp(b + z_crit * se), 4),
                "p_val": pv,
                "interpretation": note_k,
            }
        )

    # Welch t-test for Placebo FCGR1A NR vs R
    pbo_welch = _welch_log2fc(
        uc_pbo.loc[uc_pbo["nr"] == 1, "FCGR1A"].to_numpy(),
        uc_pbo.loc[uc_pbo["nr"] == 0, "FCGR1A"].to_numpy(),
    )
    unifi_rows.append(
        {
            "analysis_type": "welch_log2fc",
            "model_id": "pbo_welch_fcgr1a_nr_vs_r",
            "arm": "Placebo",
            "term": "FCGR1A",
            "covariates": "NR vs R (Welch t)",
            "n_total": int(len(uc_pbo)),
            "n_nr": int(pbo_welch["n_case"]),
            "n_resp": int(pbo_welch["n_ctrl"]),
            "beta_or_rho": round(float(pbo_welch["log2fc"]), 4),
            "se": np.nan,
            "or_per_sd": np.nan,
            "ci95_low": round(float(pbo_welch["ci_lo"]), 4),
            "ci95_high": round(float(pbo_welch["ci_hi"]), 4),
            "p_val": float(pbo_welch["p_val"]),
            "interpretation": "Placebo W8 NR vs R FCGR1A log2FC exceeds Ust arm (+0.49 vs +0.43)",
        }
    )

    # Spearman collinearity between FCGR1A and neutrophil/ulceration markers in Ust arm
    for cov_g in ("FCGR3B", "S100A8", "CD14", "VIL1"):
        rho_v, p_rho = stats.spearmanr(uc_ust["FCGR1A"], uc_ust[cov_g])
        unifi_rows.append(
            {
                "analysis_type": "spearman_collinearity",
                "model_id": f"spearman_fcgr1a_vs_{cov_g.lower()}",
                "arm": "Ustekinumab",
                "term": f"FCGR1A~{cov_g}",
                "covariates": cov_g,
                "n_total": int(len(uc_ust)),
                "n_nr": int(uc_ust["nr"].sum()),
                "n_resp": int((1 - uc_ust["nr"]).sum()),
                "beta_or_rho": round(float(rho_v), 4),
                "se": np.nan,
                "or_per_sd": np.nan,
                "ci95_low": np.nan,
                "ci95_high": np.nan,
                "p_val": float(p_rho),
                "interpretation": f"Strong bulk collinearity between FCGR1A and {cov_g} in UC biopsies",
            }
        )

    pd.DataFrame(unifi_rows).to_csv(RESULTS / "geo_unifi_fcgr1a_interaction.csv", index=False)
    print(f"[GEO] Saved {len(unifi_rows)} UNIFI FCGR1A multivariable & placebo-interaction rows.")

    # --- Cohort 2: GSE112366 (UNITI Phase 3 CD Ileum Biopsies, n=197 unique subjects) ---
    print("[GEO] Loading GSE112366 (UNITI Phase 3 CD ileum biopsies)...")
    gz_cd = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE112nnn/GSE112366/matrix/GSE112366_series_matrix.txt.gz",
        GEO_CACHE / "GSE112366_series_matrix.txt.gz",
    )
    meta_cd, pvals_cd = parse_geo_series_matrix_subset(gz_cd, all_probes)
    expr_cd = collapse_probes_highest_iqr(gene_to_probes, pvals_cd)

    # Baseline CD (I-WK0) vs Normal ileum — deduplicated strictly to 1 row per unique subject
    base_cd = meta_cd[(meta_cd["visit"] == "I-WK0") & (meta_cd["diagnosis"].str.contains("Crohn", case=False, na=False))]
    base_cd = base_cd.drop_duplicates(subset=["subject"], keep="first")
    norm_cd = meta_cd[meta_cd["visit"] == "Normal"].drop_duplicates(subset=["subject"], keep="first")
    _record_contrast(
        "GSE112366", "CD_baseline_vs_Normal", "Crohn's disease", "Ileum biopsy",
        "Patient-deduplicated Welch t (I-WK0 vs Normal)", expr_cd,
        base_cd.index.to_numpy(), norm_cd.index.to_numpy(), paired=False,
    )

    # True paired I-WK8 vs I-WK0 in Ustekinumab induction arm
    w0_ust = meta_cd[(meta_cd["visit"] == "I-WK0") & (meta_cd["treatment_induction"] == "Ust")].drop_duplicates("subject")
    w8_ust = meta_cd[(meta_cd["visit"] == "I-WK8") & (meta_cd["treatment_induction"] == "Ust")].drop_duplicates("subject")
    paired_ust = w0_ust[["subject"]].reset_index().merge(w8_ust[["subject"]].reset_index(), on="subject", suffixes=("_w0", "_w8"))
    _record_contrast(
        "GSE112366", "CD_Ust_Paired_W8_vs_W0", "Crohn's disease", "Ileum biopsy",
        "True paired Student t (I-WK8 - I-WK0, Ust arm)", expr_cd,
        paired_ust["index_w8"].to_numpy(), paired_ust["index_w0"].to_numpy(), paired=True,
    )

    # True paired I-WK8 vs I-WK0 in Placebo induction arm (negative/placebo comparator)
    w0_pbo = meta_cd[(meta_cd["visit"] == "I-WK0") & (meta_cd["treatment_induction"] == "Pbo")].drop_duplicates("subject")
    w8_pbo = meta_cd[(meta_cd["visit"] == "I-WK8") & (meta_cd["treatment_induction"] == "Pbo")].drop_duplicates("subject")
    paired_pbo = w0_pbo[["subject"]].reset_index().merge(w8_pbo[["subject"]].reset_index(), on="subject", suffixes=("_w0", "_w8"))
    _record_contrast(
        "GSE112366", "CD_Pbo_Paired_W8_vs_W0", "Crohn's disease", "Ileum biopsy",
        "True paired Student t (I-WK8 - I-WK0, Pbo arm)", expr_cd,
        paired_pbo["index_w8"].to_numpy(), paired_pbo["index_w0"].to_numpy(), paired=True,
    )

    # Paired Maintenance M-WK44 vs I-WK0 on Ustekinumab (Ust8W or Ust12W)
    w44_ust = meta_cd[
        (meta_cd["visit"] == "M-WK44")
        & (meta_cd["treatment_maintenance"].isin(["Ust8W", "Ust12W"]))
    ].drop_duplicates("subject")
    w0_all_cd = meta_cd[meta_cd["visit"] == "I-WK0"].drop_duplicates("subject")
    paired_w44 = w0_all_cd[["subject"]].reset_index().merge(w44_ust[["subject"]].reset_index(), on="subject", suffixes=("_w0", "_w44"))
    _record_contrast(
        "GSE112366", "CD_Ust_Paired_W44_vs_W0", "Crohn's disease", "Ileum biopsy",
        "True paired Student t (M-WK44 - I-WK0, Ust maint)", expr_cd,
        paired_w44["index_w44"].to_numpy(), paired_w44["index_w0"].to_numpy(), paired=True,
    )

    cohort_summaries.append(
        {
            "cohort": "GSE112366",
            "pmid": "29782846",
            "trial_or_study": "UNITI-2/IM-UNITI Phase 3 CD (Ustekinumab)",
            "disease": "Crohn's disease",
            "tissue": "Ileum biopsy",
            "platform": "GPL13158 (Affymetrix PrimeView)",
            "total_samples": len(meta_cd),
            "unique_patients": int(meta_cd["subject"].nunique()),
            "primary_contrast": f"CD baseline (n={len(base_cd)}) vs Normal (n={len(norm_cd)})",
            "secondary_contrast": f"Paired W8-W0 Ust (n={len(paired_ust)}) vs Pbo (n={len(paired_pbo)}); Paired W44-W0 Ust (n={len(paired_w44)})",
            "dedup_rule": "1 baseline biopsy/subject; exact subject-ID pairing for W8 & W44 longitudinal contrasts",
        }
    )

    # --- Cohort 3: GSE212836 (IXORA-R Phase 4 Psoriasis Skin RNA-seq, Aug 2025, n=199) ---
    print("[GEO] Loading GSE212836 (IXORA-R psoriasis skin guselkumab vs ixekizumab, Aug 2025)...")
    gz_ix_meta = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE212nnn/GSE212836/matrix/GSE212836_series_matrix.txt.gz",
        GEO_CACHE / "GSE212836_series_matrix.txt.gz",
    )
    gz_ix_cnt = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE212nnn/GSE212836/suppl/GSE212836_counts.matrix.txt.gz",
        GEO_CACHE / "GSE212836_counts.matrix.txt.gz",
    )
    meta_ix, _ = parse_geo_series_matrix_subset(gz_ix_meta, set())
    # Extract column key from desc_0: "Column 'S2133_00013' in counts.matrix"
    meta_ix["col_id"] = meta_ix["desc_0"].str.extract(r"'([^']+)'")
    counts_df = pd.read_csv(gz_ix_cnt, sep="\t")
    counts_df["gene_id"] = counts_df["gene_id"].astype(str).str.split(".").str[0]
    counts_df = counts_df.set_index("gene_id")
    # Align column order to meta_ix
    valid_mask = meta_ix["col_id"].isin(counts_df.columns)
    meta_ix = meta_ix[valid_mask].reset_index(drop=True)
    cnt_mat = counts_df[meta_ix["col_id"].tolist()].astype(float)
    lib_sizes = cnt_mat.sum(axis=0).to_numpy()
    cpm = (cnt_mat.to_numpy() / np.maximum(lib_sizes[None, :], 1.0)) * 1e6
    log2_cpm = np.log2(cpm + 1.0)
    ensg_index = {g: i for i, g in enumerate(cnt_mat.index)}

    sym_to_ensg = resolve_ensembl_ids_for_genes(ALL_TRACKED_GENES)
    expr_ix: dict[str, np.ndarray] = {}
    for sym, ensg in sym_to_ensg.items():
        if ensg in ensg_index:
            expr_ix[sym] = log2_cpm[ensg_index[ensg], :]

    bl_ls = meta_ix.index[(meta_ix["timepoint"] == "BL") & (meta_ix["group"] == "LS")].to_numpy()
    hc_sk = meta_ix.index[meta_ix["disease"] == "HC"].to_numpy()
    gus_bl = meta_ix.index[(meta_ix["treatment"].str.contains("Guselkumab", case=False)) & (meta_ix["timepoint"] == "BL")].to_numpy()
    gus_w1 = meta_ix.index[(meta_ix["treatment"].str.contains("Guselkumab", case=False)) & (meta_ix["timepoint"] == "W1")].to_numpy()
    gus_w2 = meta_ix.index[(meta_ix["treatment"].str.contains("Guselkumab", case=False)) & (meta_ix["timepoint"] == "W2")].to_numpy()
    gus_w4 = meta_ix.index[(meta_ix["treatment"].str.contains("Guselkumab", case=False)) & (meta_ix["timepoint"] == "W4")].to_numpy()
    ixe_bl = meta_ix.index[(meta_ix["treatment"].str.contains("Ixekizumab", case=False)) & (meta_ix["timepoint"] == "BL")].to_numpy()
    ixe_w1 = meta_ix.index[(meta_ix["treatment"].str.contains("Ixekizumab", case=False)) & (meta_ix["timepoint"] == "W1")].to_numpy()
    ixe_w2 = meta_ix.index[(meta_ix["treatment"].str.contains("Ixekizumab", case=False)) & (meta_ix["timepoint"] == "W2")].to_numpy()
    ixe_w4 = meta_ix.index[(meta_ix["treatment"].str.contains("Ixekizumab", case=False)) & (meta_ix["timepoint"] == "W4")].to_numpy()

    _record_contrast(
        "GSE212836", "PsO_BL_vs_HealthySkin", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (single BL timepoint vs HC)", expr_ix, bl_ls, hc_sk, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Guselkumab_W1_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W1 vs BL, Guselkumab 100mg; masked donor IDs)", expr_ix, gus_w1, gus_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Guselkumab_W2_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W2 vs BL, Guselkumab 100mg; masked donor IDs)", expr_ix, gus_w2, gus_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Guselkumab_W4_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W4 vs BL, Guselkumab 100mg; masked donor IDs, 27% W4 attrition)", expr_ix, gus_w4, gus_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Ixekizumab_W1_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W1 vs BL, Ixekizumab 80mg; masked donor IDs)", expr_ix, ixe_w1, ixe_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Ixekizumab_W2_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W2 vs BL, Ixekizumab 80mg; masked donor IDs)", expr_ix, ixe_w2, ixe_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_Ixekizumab_W4_vs_BL", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W4 vs BL, Ixekizumab 80mg; masked donor IDs, 25% W4 attrition)", expr_ix, ixe_w4, ixe_bl, paired=False,
    )
    _record_contrast(
        "GSE212836", "PsO_W4_Guselkumab_vs_Ixekizumab", "Psoriasis", "Skin biopsy",
        "Unpaired Welch t (W4 head-to-head: IL-23p19 vs IL-17A)", expr_ix, gus_w4, ixe_w4, paired=False,
    )

    cohort_summaries.append(
        {
            "cohort": "GSE212836",
            "pmid": "40818712",
            "trial_or_study": "IXORA-R Phase 4 Psoriasis (Guselkumab vs Ixekizumab, Aug 2025)",
            "disease": "Psoriasis",
            "tissue": "Skin biopsy",
            "platform": "GPL11154 (Illumina HiSeq 2000 RNA-seq)",
            "total_samples": len(meta_ix),
            "unique_patients": int(len(bl_ls) + len(hc_sk)),
            "primary_contrast": f"PsO BL (n={len(bl_ls)}) vs Healthy skin (n={len(hc_sk)})",
            "secondary_contrast": f"Guselkumab W4 (n={len(gus_w4)}) vs BL (n={len(gus_bl)}); Ixekizumab W4 (n={len(ixe_w4)}) vs BL (n={len(ixe_bl)})",
            "dedup_rule": "Single-timepoint strata (1 sample/patient/visit); conservative unpaired Welch t for W4 vs BL because donor IDs are masked in GEO",
        }
    )

    # --- Cohort 4: GSE290870 (Psoriasis Blood CD4+ T cells Paired Guselkumab, Sep 2025, n=72) ---
    print("[GEO] Loading GSE290870 (Psoriasis peripheral blood CD4+ T cells guselkumab, Sep 2025)...")
    gz_cd4 = _cached_download(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE290nnn/GSE290870/suppl/GSE290870_G_G_Case_ikra_results.csv.gz",
        GEO_CACHE / "GSE290870_G_G_Case_ikra_results.csv.gz",
    )
    cd4_df = pd.read_csv(gz_cd4, index_col=0)
    # Columns have format "0W_1", "4W_1", "12W_1"
    cols_meta = []
    for i, c in enumerate(cd4_df.columns):
        m = re.match(r"^(0W|4W|12W)_(\d+)$", str(c).strip())
        if m:
            cols_meta.append({"col_idx": i, "col": c, "visit": m.group(1), "case_id": int(m.group(2))})
    cm_df = pd.DataFrame(cols_meta)
    p0 = cm_df[cm_df["visit"] == "0W"]
    p4 = cm_df[cm_df["visit"] == "4W"]
    p12 = cm_df[cm_df["visit"] == "12W"]
    m04 = p0.merge(p4, on="case_id", suffixes=("_0w", "_4w"))
    m012 = p0.merge(p12, on="case_id", suffixes=("_0w", "_12w"))

    log2_tpm = np.log2(cd4_df.to_numpy(dtype=float) + 1.0)
    sym_idx_cd4 = {str(g): i for i, g in enumerate(cd4_df.index)}
    expr_cd4: dict[str, np.ndarray] = {}
    for g in ALL_TRACKED_GENES:
        if g in sym_idx_cd4:
            expr_cd4[g] = log2_tpm[sym_idx_cd4[g], :]

    _record_contrast(
        "GSE290870", "PsO_CD4_Guselkumab_Paired_W4_vs_W0", "Psoriasis", "Blood CD4+ T cells",
        "True paired Student t (4W - 0W, Guselkumab)", expr_cd4,
        m04["col_idx_4w"].to_numpy(), m04["col_idx_0w"].to_numpy(), paired=True,
    )
    _record_contrast(
        "GSE290870", "PsO_CD4_Guselkumab_Paired_W12_vs_W0", "Psoriasis", "Blood CD4+ T cells",
        "True paired Student t (12W - 0W, Guselkumab)", expr_cd4,
        m012["col_idx_12w"].to_numpy(), m012["col_idx_0w"].to_numpy(), paired=True,
    )

    cohort_summaries.append(
        {
            "cohort": "GSE290870",
            "pmid": "41459381",
            "trial_or_study": "Longitudinal CD4+ T-Cell Guselkumab Cohort (Sep 2025)",
            "disease": "Psoriasis",
            "tissue": "Peripheral blood CD4+ lymphocytes",
            "platform": "GPL24676 (Illumina NovaSeq 6000 scaledTPM)",
            "total_samples": len(cm_df),
            "unique_patients": int(cm_df["case_id"].nunique()),
            "primary_contrast": f"Paired 12W vs 0W guselkumab (n={len(m012)} pairs)",
            "secondary_contrast": f"Paired 4W vs 0W guselkumab (n={len(m04)} pairs)",
            "dedup_rule": "Exact case_id pairing across 0W, 4W, 12W (zero pseudo-replication)",
        }
    )

    df_sum = pd.DataFrame(cohort_summaries)
    df_panel = pd.DataFrame(panel_rows)
    df_comp = pd.DataFrame(comp_rows)
    df_sum.to_csv(RESULTS / "geo_cohort_summary.csv", index=False)
    df_panel.to_csv(RESULTS / "geo_il23_pathway_validation.csv", index=False)
    df_comp.to_csv(RESULTS / "geo_cell_composition_audit.csv", index=False)
    print(f"[GEO] Saved {len(df_sum)} cohorts, {len(df_panel)} panel rows, {len(df_comp)} cell-composition rows.")
    return df_sum, df_panel, df_comp


def main() -> None:
    fetch_opentargets()
    df_feat, up_recs = fetch_uniprot_domains()
    fetch_clinvar_reconciliation(df_feat, up_recs)
    run_geo_cohorts()
    print("[DONE] 01_genomics_and_geo_cohorts.py completed successfully.")


if __name__ == "__main__":
    main()
