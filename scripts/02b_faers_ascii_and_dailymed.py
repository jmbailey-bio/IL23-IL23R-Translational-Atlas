#!/usr/bin/env python3
"""FDA FAERS quarterly ASCII pharmacovigilance (2024Q3-2026Q3) and 2026 DailyMed
SPL prescribing-information audit for selective IL-23p19 antagonists
(risankizumab, guselkumab, mirikizumab, tildrakizumab), first-in-class oral
IL-23R macrocyclic peptide (icotrokinra), and shared IL-12/23p40 blockade
(ustekinumab + 2025-2026 biosimilars) in IBD (UC & CD) and Psoriasis.

Reads official FDA FAERS ASCII zips from .cache/faers_ascii/ with automatic
fallback download from fis.fda.gov. Zero local user paths are hardcoded.
OpenFDA JSON error-handling policy (HTTP 404 NOT_FOUND/'No matches found' -> 0;
raise RuntimeError on ENDPOINT_NOT_FOUND or exhausted retries) lives in
scripts/02_openfda_faers_ddi_and_labels.py.
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
FAERS_DIR = ROOT / ".cache" / "faers_ascii"
LABEL_CACHE = ROOT / ".cache" / "dailymed"
RESULTS = ROOT / "results"
FAERS_DIR.mkdir(parents=True, exist_ok=True)
LABEL_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("faers_core", ROOT / "scripts" / "02_openfda_faers_ddi_and_labels.py")
assert _spec and _spec.loader
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

QUARTERS = ["2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2", "2026Q3"]
FULL_START = "20240701"
TREMFYA_UC_START = "20240911"  # FDA approval of guselkumab (TREMFYA) for UC
OMVOH_CD_START = "20250115"    # FDA approval of mirikizumab (OMVOH) for CD
TREMFYA_CD_START = "20250320"  # FDA approval of guselkumab (TREMFYA) for CD
ICOTYDE_START = "20260401"     # First-wave 2026Q2-Q3 post-marketing window for icotrokinra (ICOTYDE)

USER_AGENT = "IL23-IL23R-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT

EUROPEAN_COUNTRIES = {
    "EU", "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
    "GB", "UK", "CH", "NO", "IS", "LI",
}
HP_OCCP_CODES = {"MD", "PH", "OT", "HP"}
AGE_UNIT_MAP = {"YR": "801", "MON": "802", "WK": "803", "DY": "804", "HR": "805", "DEC": "800"}
SERIOUS_OUTCOMES = {"DE", "LT", "HO", "DS", "CA", "RI", "OT"}

ALL_DDI_CODRUG_TOKENS = sorted({g.upper() for sc in mod.DDI_SCENARIOS for g in sc["codrug_generics"]})

LABEL_BRANDS = [
    ("SKYRIZI", "RISANKIZUMAB-RZAA", "Selective IL-23p19 mAb (Fc-silenced IgG1)", "risankizumab"),
    ("TREMFYA", "GUSELKUMAB", "Selective IL-23p19 mAb (Fc-wildtype IgG1)", "guselkumab"),
    ("OMVOH", "MIRIKIZUMAB-MRKZ", "Selective IL-23p19 mAb (IgG4)", "mirikizumab"),
    ("ILUMYA", "TILDRAKIZUMAB-ASMN", "Selective IL-23p19 mAb (IgG1)", "tildrakizumab"),
    ("STELARA", "USTEKINUMAB", "Shared IL-12/23p40 mAb (IgG1)", "ustekinumab"),
    ("ICOTYDE", "ICOTROKINRA", "Oral macrocyclic IL-23R peptide antagonist", "icotrokinra"),
]


# ---------------------------------------------------------------------------
# 1. Official 2026 DailyMed SPL XML Prescribing Information Audit
# ---------------------------------------------------------------------------

def _spl_section_text(root: ET.Element, loinc_code: str) -> str:
    ns = {"hl7": "urn:hl7-org:v3"}
    chunks: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            txt = " ".join(" ".join(sec.itertext()).split())
            if txt:
                chunks.append(txt)
    return " ".join(chunks)


def _spl_section_subtitles(root: ET.Element, loinc_code: str) -> list[str]:
    """Extract clean subsection <title> strings directly from HL7 SPL XML."""
    ns = {"hl7": "urn:hl7-org:v3"}
    out: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            for t in sec.findall(".//hl7:component/hl7:section/hl7:title", ns):
                txt = " ".join("".join(t.itertext()).split()).strip().rstrip(".")
                if txt and txt not in out:
                    out.append(txt)
    return out


def _spl_effective_date(root: ET.Element) -> str:
    ns = {"hl7": "urn:hl7-org:v3"}
    et_el = root.find("hl7:effectiveTime", ns)
    raw = str(et_el.attrib.get("value") or "").strip() if et_el is not None else ""
    if len(raw) >= 8 and raw[:8].isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return ""


def _spl_initial_marketing_date(root: ET.Element) -> tuple[str, str]:
    """Return earliest marketingAct/effectiveTime/low (YYYY-MM-DD) and SPL versionNumber."""
    ns = {"hl7": "urn:hl7-org:v3"}
    lows = sorted(
        {
            str(el.attrib.get("value") or "").strip()
            for el in root.findall(".//hl7:marketingAct/hl7:effectiveTime/hl7:low", ns)
            if len(str(el.attrib.get("value") or "").strip()) >= 8
            and str(el.attrib.get("value") or "").strip()[:8].isdigit()
        }
    )
    init_mkt = f"{lows[0][:4]}-{lows[0][4:6]}-{lows[0][6:8]}" if lows else ""
    ver_el = root.find("hl7:versionNumber", ns)
    ver_num = str(ver_el.attrib.get("value") or "").strip() if ver_el is not None else ""
    return init_mkt, ver_num


def _spl_indication_items(root: ET.Element, loinc_code: str = "34067-9") -> list[str]:
    subtitles = _spl_section_subtitles(root, loinc_code)
    if subtitles:
        return subtitles
    ns = {"hl7": "urn:hl7-org:v3"}
    items: list[str] = []
    for sec in root.findall(".//hl7:section", ns):
        el = sec.find("hl7:code", ns)
        if el is not None and el.attrib.get("code") == loinc_code:
            for it in sec.findall(".//hl7:list/hl7:item", ns):
                txt = " ".join("".join(it.itertext()).split()).strip().rstrip(".;")
                txt = re.sub(r"\s*\(\s*1(?:\.\d+)?\s*\)\s*$", "", txt).strip()
                if txt and txt not in items:
                    items.append(txt)
            if items:
                return items
    return []


def _spl_approval_and_sponsor(root: ET.Element, fallback_blob: str) -> tuple[str, str]:
    ns = {"hl7": "urn:hl7-org:v3"}
    app_num = ""
    for el in root.findall(".//hl7:approval/hl7:id", ns):
        ext = str(el.attrib.get("extension") or "").strip()
        if re.match(r"^(BLA|NDA)\d{6}$", ext, re.I):
            app_num = ext.upper()
            break
    if not app_num:
        m = re.search(r"\b(BLA|NDA)\s*(\d{6})\b", fallback_blob, re.I)
        if m:
            app_num = (m.group(1) + m.group(2)).upper()
    sponsor = ""
    org = root.find(".//hl7:author//hl7:representedOrganization/hl7:name", ns)
    if org is not None and org.text:
        sponsor = " ".join(org.text.split())
    return app_num, sponsor


def audit_dailymed_labels() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    excerpts: dict[str, Any] = {}
    for brand, generic, drug_class, title_key in LABEL_BRANDS:
        resp = SESSION.get(
            "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json",
            params={"drug_name": brand, "pagesize": 10},
            timeout=40,
        )
        resp.raise_for_status()
        hits = resp.json().get("data") or []
        chosen = None
        for h in hits:
            t_low = str(h.get("title") or "").lower()
            if title_key in t_low or brand.lower() in t_low:
                chosen = h
                break
        if chosen is None:
            raise RuntimeError(f"DailyMed SPL NOT_FOUND for brand {brand}: {hits[:3]}")

        setid = chosen["setid"]
        xml_path = LABEL_CACHE / f"dailymed_{setid}.xml"
        if not xml_path.exists():
            r_xml = SESSION.get(f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml", timeout=60)
            r_xml.raise_for_status()
            xml_path.write_bytes(r_xml.content)

        raw_xml = xml_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw_xml)
        full_text = " ".join(" ".join(root.itertext()).split())

        bw = _spl_section_text(root, "34066-1")
        ind = _spl_section_text(root, "34067-9")
        wp = _spl_section_text(root, "43685-7")
        ar = _spl_section_text(root, "34084-4")
        ddi = _spl_section_text(root, "34073-7")
        cp = _spl_section_text(root, "34090-1")

        app_num, sponsor = _spl_approval_and_sponsor(root, full_text)
        m_init = re.search(r"Initial U\.S\. Approval:\s*(\d{4})", full_text)
        init_year = m_init.group(1) if m_init else ""
        eff_date = _spl_effective_date(root)
        init_mkt_date, spl_ver = _spl_initial_marketing_date(root)

        xml_inds = _spl_indication_items(root, "34067-9")
        if xml_inds:
            ind_titles = xml_inds
            n_ind = len(ind_titles)
        else:
            n_ind, ind_titles = mod.count_fda_indications(ind)

        sec5_list = _spl_section_subtitles(root, "43685-7")

        ind_pso = bool(re.search(r"plaque psoriasis", ind, re.I))
        ind_psa = bool(re.search(r"psoriatic arthritis", ind, re.I))
        ind_cd = bool(re.search(r"crohn", ind, re.I))
        ind_uc = bool(re.search(r"ulcerative colitis", ind, re.I))

        has_boxed = bool(bw.strip())
        sec5_hepato = bool(re.search(r"hepatotox|liver injury|drug[- ]induced liver|transaminase|bilirubin", wp, re.I))
        sec5_tb = bool(re.search(r"tuberculosis", wp, re.I))
        sec5_infect = bool(re.search(r"\binfection", wp, re.I))
        sec5_hypersens = bool(re.search(r"hypersensitivity|anaphylax", wp, re.I))
        sec5_malignancy = bool(re.search(r"malignan", wp, re.I))
        sec5_pres = bool(re.search(r"posterior reversible encephalopathy", wp, re.I) or re.search(r"\bPRES\b", wp))
        sec5_noninf_pneum = bool(re.search(r"noninfectious pneumonia|interstitial pneumonia|eosinophilic pneumonia", wp, re.I))
        sec5_theoretical_infect = bool(re.search(r"theoretical risk for vulnerability to particular infections", wp, re.I))
        sec5_live_vaccines = bool(re.search(r"live vaccine|live[- ]attenuated|immunization", wp + " " + ddi, re.I))
        sec7_cyp = bool(re.search(r"CYP450|cytochrome P450", ddi, re.I))

        rows.append(
            {
                "brand": brand,
                "generic": generic,
                "drug_class": drug_class,
                "application_number": app_num,
                "sponsor": sponsor,
                "initial_us_approval_year": init_year,
                "initial_marketing_date": init_mkt_date,
                "spl_version": spl_ver,
                "spl_effective_date": eff_date,
                "spl_published_date": chosen.get("published_date", ""),
                "spl_set_id": setid,
                "n_fda_indications": n_ind,
                "indication_sections": "; ".join(ind_titles),
                "indicated_pso": ind_pso,
                "indicated_psa": ind_psa,
                "indicated_cd": ind_cd,
                "indicated_uc": ind_uc,
                "has_boxed_warning": has_boxed,
                "sec5_hepatotoxicity": sec5_hepato,
                "sec5_tuberculosis": sec5_tb,
                "sec5_infections": sec5_infect,
                "sec5_hypersensitivity": sec5_hypersens,
                "sec5_malignancy": sec5_malignancy,
                "sec5_pres": sec5_pres,
                "sec5_noninfectious_pneumonia": sec5_noninf_pneum,
                "sec5_theoretical_infections": sec5_theoretical_infect,
                "live_vaccine_precaution": sec5_live_vaccines,
                "sec7_cyp450_mention": sec7_cyp,
                "sec5_subsections": "; ".join(sec5_list),
                "boxed_warning_chars": len(bw),
                "warnings_chars": len(wp),
                "adverse_reactions_chars": len(ar),
                "ddi_chars": len(ddi),
                "source": "DailyMed SPL XML v2 (2026 live pull)",
            }
        )
        excerpts[brand] = {
            "spl_set_id": setid,
            "application_number": app_num,
            "initial_marketing_date": init_mkt_date,
            "spl_version": spl_ver,
            "effective_date": eff_date,
            "published_date": chosen.get("published_date", ""),
            "sec5_subsections": sec5_list,
            "boxed_warning_full": bw,
            "indications_and_usage_full": ind,
            "warnings_and_precautions_full": wp,
            "adverse_reactions_excerpt": ar[:6000],
            "drug_interactions_full": ddi,
            "clinical_pharmacology_excerpt": cp[:6000],
        }
        print(
            f"LABEL {brand:10s} | {app_num:10s} | init={init_year} | eff={eff_date} | "
            f"PsO={ind_pso} PsA={ind_psa} CD={ind_cd} UC={ind_uc} | "
            f"Hepato={sec5_hepato} | PRES={sec5_pres} | NonInfPneu={sec5_noninf_pneum} | Malig={sec5_malignancy}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "fda_label_warnings.csv", index=False)
    (RESULTS / "fda_2026_label_excerpts.json").write_text(json.dumps(excerpts, indent=2), encoding="utf-8")
    return df


# ---------------------------------------------------------------------------
# 2. FDA FAERS ASCII Quarterly Archive Loader (2024Q3-2026Q3)
# ---------------------------------------------------------------------------

def ensure_faers_archive(quarter: str) -> Path:
    path = FAERS_DIR / f"faers_ascii_{quarter}.zip"
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    url = f"https://fis.fda.gov/content/Exports/faers_ascii_{quarter}.zip"
    print(f"Downloading missing FAERS archive {quarter} from {url}...", flush=True)
    resp = SESSION.get(url, timeout=300, stream=True)
    if resp.status_code == 404:
        raise RuntimeError(f"FAERS archive NOT_FOUND at {url}")
    resp.raise_for_status()
    with path.open("wb") as fh:
        for chunk in resp.iter_content(chunk_size=262144):
            if chunk:
                fh.write(chunk)
    return path


def _zip_member(zf: zipfile.ZipFile, kind: str) -> str:
    hits = [n for n in zf.namelist() if re.search(rf"{kind}\d{{2}}Q\d\.TXT$", n.upper()) or n.upper().endswith(f"{kind}.TXT")]
    if not hits:
        hits = [n for n in zf.namelist() if kind in Path(n).name.upper() and n.upper().endswith(".TXT")]
    if not hits:
        raise RuntimeError(f"Missing {kind} member in {zf.filename}")
    return hits[0]


def _iter_faers_rows(zf: zipfile.ZipFile, kind: str):
    name = _zip_member(zf, kind)
    raw = zf.read(name).decode("latin-1", errors="replace")
    reader = csv.reader(io.StringIO(raw), delimiter="$")
    header = [h.strip().lower() for h in next(reader)]
    hlen = len(header)
    for row in reader:
        if len(row) < hlen:
            row = row + [""] * (hlen - len(row))
        yield dict(zip(header, (c.strip() for c in row)))


def _hit_index_drugs(name: str, prod_ai: str) -> list[str]:
    blob = f"{name} {prod_ai}".upper()
    return [drug for drug, tokens in mod.DRUGS.items() if any(tok in blob for tok in tokens)]


def _hit_codrug(name: str, prod_ai: str) -> bool:
    blob = f"{name} {prod_ai}".upper()
    return any(tok in blob for tok in ALL_DDI_CODRUG_TOKENS)


def _indi_families(pt: str) -> set[str]:
    up = " ".join(pt.upper().split())
    fams: set[str] = set()
    if up in mod.UC_INDICATIONS:
        fams.add("UC")
        fams.add("IBD")
    if up in mod.CD_INDICATIONS:
        fams.add("CD")
        fams.add("IBD")
    if up in mod.IBD_INDICATIONS:
        fams.add("IBD")
    if up in mod.PSO_INDICATIONS:
        fams.add("PSO")
    return fams


def _iter_faers_fast(zf: zipfile.ZipFile, kind: str):
    """Yield (header_idx_map, cols_list) quickly via $-split (5-8x faster than csv.reader dicts)."""
    name = _zip_member(zf, kind)
    raw = zf.read(name).decode("latin-1", errors="replace")
    lines = raw.splitlines()
    if not lines:
        return {}, []
    hdr = [h.strip().lower() for h in lines[0].split("$")]
    idx = {h: i for i, h in enumerate(hdr)}
    return idx, lines[1:]


def load_faers_quarters() -> tuple[list[dict[str, Any]], str, int, dict[str, Any]]:
    """Two-pass global-latest FAERS ASCII loader across all 9 quarters (2024Q3-2026Q3).

    Pass 1 scans ALL DELETE files and ALL DEMO rows across all 9 quarters BEFORE any
    drug/indication filtering to record the globally latest (caseversion, fda_dt, primaryid)
    for every caseid (eliminating stale superseded versions!).
    Pass 2 loads winning IL-23/p40/IL-23R IBD/PSO cases (with lit_ref, mfr_sndr, rept_cod,
    outcomes) AND computes intrinsic IBD thiopurine hepatic baseline without ustekinumab.
    """
    deleted_caseids: set[str] = set()
    best_for_case: dict[str, tuple[int, str, str]] = {}

    print("[FAERS Pass 1] Computing global latest caseversion across all 9 quarters (all DEMO rows)...", flush=True)
    for quarter in QUARTERS:
        zpath = ensure_faers_archive(quarter)
        with zipfile.ZipFile(zpath) as zf:
            for dname in [n for n in zf.namelist() if "DELETE" in n.upper() and n.upper().endswith(".TXT")]:
                for line in zf.read(dname).decode("latin-1", errors="replace").splitlines():
                    cid = line.strip()
                    if cid.isdigit():
                        deleted_caseids.add(cid)
            hidx, lines = _iter_faers_fast(zf, "DEMO")
            i_pid = hidx["primaryid"]
            i_cid = hidx["caseid"]
            i_ver = hidx["caseversion"]
            i_fdt = hidx.get("fda_dt", -1)
            i_rdt = hidx.get("rept_dt", -1)
            for line in lines:
                cols = line.split("$")
                if len(cols) <= max(i_pid, i_cid, i_ver):
                    continue
                pid = cols[i_pid].strip()
                cid = cols[i_cid].strip() or pid
                vs = cols[i_ver].strip()
                cv = int(vs) if vs.isdigit() else 1
                fdt = (cols[i_fdt].strip() if 0 <= i_fdt < len(cols) else "") or (
                    cols[i_rdt].strip() if 0 <= i_rdt < len(cols) else ""
                )
                key = (cv, fdt, pid, quarter)
                prev = best_for_case.get(cid)
                if prev is None or key > prev:
                    best_for_case[cid] = key

    winning_by_q: dict[str, set[str]] = {q: set() for q in QUARTERS}
    for cid, (_, _, pid, q_win) in best_for_case.items():
        if cid not in deleted_caseids:
            winning_by_q[q_win].add(pid)
    n_win_tot = sum(len(s) for s in winning_by_q.values())
    del best_for_case
    print(
        f"[FAERS Pass 1] Retained {n_win_tot:,} globally latest non-deleted (primaryid, quarter) winners "
        f"(applied {len(deleted_caseids):,} FDA DELETE caseids).",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    thio_tokens = ("AZATHIOPRINE", "MERCAPTOPURINE", "IMURAN", "PURINETHOL")
    hep_pts = mod.ENDPOINT_BY_ID["hepatic_broad_comp"]["pts"]
    # Intrinsic IBD thiopurine hepatic baseline (without UST; and without any IL-23/UST drug)
    thio_no_ust_rl = [0, 0]   # report-level IBD
    thio_no_ust_de = [0, 0]   # drug-entry IBD
    thio_no_any_rl = [0, 0]   # report-level IBD without any IL-23/UST

    for quarter in QUARTERS:
        zpath = ensure_faers_archive(quarter)
        win_q = winning_by_q[quarter]
        print(f"[FAERS Pass 2] Parsing winning cases in {quarter}...", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            # 1. Scan DRUG for win_q hitting index drugs OR thiopurines
            hidx, lines = _iter_faers_fast(zf, "DRUG")
            i_pid = hidx["primaryid"]
            i_dn = hidx.get("drugname", -1)
            i_ai = hidx.get("prod_ai", -1)
            i_seq = hidx.get("drug_seq", -1)
            i_role = hidx.get("role_cod", -1)

            index_pids: set[str] = set()
            ust_pids: set[str] = set()
            thio_pids: set[str] = set()
            thio_seqs: dict[str, set[str]] = {}
            for line in lines:
                cols = line.split("$")
                if len(cols) <= i_pid:
                    continue
                pid = cols[i_pid].strip()
                if pid not in win_q:
                    continue
                dn = cols[i_dn].strip() if 0 <= i_dn < len(cols) else ""
                ai = cols[i_ai].strip() if 0 <= i_ai < len(cols) else ""
                hits = _hit_index_drugs(dn, ai)
                if hits:
                    index_pids.add(pid)
                    if "USTEKINUMAB" in hits:
                        ust_pids.add(pid)
                blob = f"{dn} {ai}".upper()
                if any(tok in blob for tok in thio_tokens):
                    thio_pids.add(pid)
                    if 0 <= i_seq < len(cols):
                        thio_seqs.setdefault(pid, set()).add(cols[i_seq].strip())

            thio_check = thio_pids - ust_pids
            need_indi = index_pids | thio_check
            if not need_indi:
                continue

            # 2. Scan INDI for index_pids & thio_check
            hidx_i, lines_i = _iter_faers_fast(zf, "INDI")
            ii_pid = hidx_i["primaryid"]
            ii_seq = hidx_i.get("indi_drug_seq", -1)
            ii_pt = hidx_i.get("indi_pt", -1)
            indi_ids: dict[str, set[str]] = {}
            indi_seq: dict[tuple[str, str], list[tuple[str, str]]] = {}
            for line in lines_i:
                cols = line.split("$")
                if len(cols) <= ii_pid:
                    continue
                pid = cols[ii_pid].strip()
                if pid not in need_indi:
                    continue
                raw_pt = cols[ii_pt].strip() if 0 <= ii_pt < len(cols) else ""
                fams = _indi_families(raw_pt)
                if fams:
                    indi_ids.setdefault(pid, set()).update(fams)
                    seq_s = cols[ii_seq].strip() if 0 <= ii_seq < len(cols) else ""
                    for fam in fams:
                        indi_seq.setdefault((pid, seq_s), []).append((fam, raw_pt))

            idx_keep = {pid for pid in index_pids if pid in indi_ids}
            thio_rl_keep = {pid for pid in thio_check if "IBD" in indi_ids.get(pid, set())}
            thio_de_keep = {
                pid
                for pid in thio_rl_keep
                if any(
                    any(fam == "IBD" for fam, _ in indi_seq.get((pid, s), []))
                    for s in thio_seqs.get(pid, set())
                )
            }

            # 3. Scan DEMO for idx_keep (capturing lit_ref, mfr_sndr, rept_cod!)
            demo: dict[str, dict[str, str]] = {}
            for row in _iter_faers_rows(zf, "DEMO"):
                pid = row.get("primaryid", "")
                if pid in idx_keep:
                    demo[pid] = row

            # 4. Collect full DRUG entries for demo
            drugs: dict[str, list[dict[str, str]]] = {}
            for line in lines:
                cols = line.split("$")
                if len(cols) <= i_pid:
                    continue
                pid = cols[i_pid].strip()
                if pid in demo:
                    drugs.setdefault(pid, []).append(
                        {
                            "drug_seq": cols[i_seq].strip() if 0 <= i_seq < len(cols) else "",
                            "role_cod": cols[i_role].strip() if 0 <= i_role < len(cols) else "",
                            "drugname": cols[i_dn].strip() if 0 <= i_dn < len(cols) else "",
                            "prod_ai": cols[i_ai].strip() if 0 <= i_ai < len(cols) else "",
                        }
                    )

            # 5. Collect THER for demo
            ther: dict[tuple[str, str], tuple[str, str]] = {}
            hidx_t, lines_t = _iter_faers_fast(zf, "THER")
            it_pid = hidx_t["primaryid"]
            it_seq = hidx_t.get("dsg_drug_seq", -1)
            it_sd = hidx_t.get("start_dt", -1)
            it_ed = hidx_t.get("end_dt", -1)
            for line in lines_t:
                cols = line.split("$")
                if len(cols) <= it_pid:
                    continue
                pid = cols[it_pid].strip()
                if pid in demo:
                    seq = cols[it_seq].strip() if 0 <= it_seq < len(cols) else ""
                    sd = cols[it_sd].strip() if 0 <= it_sd < len(cols) else ""
                    ed = cols[it_ed].strip() if 0 <= it_ed < len(cols) else ""
                    if sd or ed:
                        prev_t = ther.get((pid, seq))
                        if prev_t is None or (len(sd) == 8 and len(prev_t[0]) != 8):
                            ther[(pid, seq)] = (sd, ed)

            # 6. Collect REAC for demo + thio_rl_keep
            reac: dict[str, list[str]] = {}
            need_reac = set(demo.keys()) | thio_rl_keep
            hidx_r, lines_r = _iter_faers_fast(zf, "REAC")
            ir_pid = hidx_r["primaryid"]
            ir_pt = hidx_r.get("pt", -1)
            for line in lines_r:
                cols = line.split("$")
                if len(cols) <= ir_pid:
                    continue
                pid = cols[ir_pid].strip()
                if pid in need_reac:
                    pt = cols[ir_pt].strip() if 0 <= ir_pt < len(cols) else ""
                    if pt:
                        reac.setdefault(pid, []).append(pt)

            for pid in thio_rl_keep:
                pts_norm = {mod.norm_ind(p) for p in reac.get(pid, [])}
                is_hep = bool(pts_norm & hep_pts)
                thio_no_ust_rl[1] += 1
                if is_hep:
                    thio_no_ust_rl[0] += 1
                if pid not in index_pids:
                    thio_no_any_rl[1] += 1
                    if is_hep:
                        thio_no_any_rl[0] += 1
                if pid in thio_de_keep:
                    thio_no_ust_de[1] += 1
                    if is_hep:
                        thio_no_ust_de[0] += 1

            # 7. Collect OUTC for demo
            outc: dict[str, set[str]] = {}
            hidx_o, lines_o = _iter_faers_fast(zf, "OUTC")
            io_pid = hidx_o["primaryid"]
            io_cod = hidx_o.get("outc_cod", -1)
            for line in lines_o:
                cols = line.split("$")
                if len(cols) <= io_pid:
                    continue
                pid = cols[io_pid].strip()
                if pid in demo:
                    oc = cols[io_cod].strip().upper() if 0 <= io_cod < len(cols) else ""
                    if oc:
                        outc.setdefault(pid, set()).add(oc)

        for pid, drow in demo.items():
            drug_rows = []
            saw_index = False
            for drug in drugs.get(pid, []):
                role = drug.get("role_cod", "").upper()
                char = "1" if role == "PS" else "3" if role == "I" else "2"
                seq = drug.get("drug_seq", "")
                fam_pairs = indi_seq.get((pid, seq), [])
                hits = _hit_index_drugs(drug.get("drugname", ""), drug.get("prod_ai", ""))
                if hits:
                    saw_index = True
                sd, ed = ther.get((pid, seq), ("", ""))
                uniq_pts = list(dict.fromkeys(fp[1] for fp in fam_pairs)) if fam_pairs else [""]
                for ipt in uniq_pts:
                    drug_rows.append(
                        {
                            "medicinalproduct": drug.get("drugname", ""),
                            "drugcharacterization": char,
                            "role_cod": role,
                            "drugindication": ipt,
                            "drugstartdate": sd,
                            "drugenddate": ed,
                            "openfda": {"generic_name": [drug.get("prod_ai", "")] if drug.get("prod_ai") else []},
                        }
                    )
            if not saw_index:
                continue

            ocodes = outc.get(pid, set())
            sex_raw = drow.get("sex", "").upper()
            sex_code = "1" if sex_raw == "M" else "2" if sex_raw == "F" else "0"
            age_cod = drow.get("age_cod", "").upper()
            rcv_dt = drow.get("fda_dt", "") or drow.get("rept_dt", "")
            init_dt = drow.get("init_fda_dt", "") or rcv_dt
            caseid = drow.get("caseid", "") or pid
            ver_s = drow.get("caseversion", "1")
            casever = int(ver_s) if ver_s.isdigit() else 1
            country = (drow.get("occr_country", "") or drow.get("reporter_country", "")).upper()
            occp = drow.get("occp_cod", "").upper()
            lit_ref = str(drow.get("lit_ref", "") or "").strip()
            mfr_sndr = str(drow.get("mfr_sndr", "") or "").strip()
            rept_cod = str(drow.get("rept_cod", "") or "").strip().upper()

            records.append(
                {
                    "safetyreportid": caseid,
                    "safetyreportversion": casever,
                    "primaryid": pid,
                    "quarter": quarter,
                    "receivedate": rcv_dt,
                    "init_fda_dt": init_dt,
                    "occurcountry": country,
                    "occp_cod": occp,
                    "lit_ref": lit_ref,
                    "mfr_sndr": mfr_sndr,
                    "rept_cod": rept_cod,
                    "outc_codes": sorted(ocodes),
                    "serious": "1" if bool(ocodes & SERIOUS_OUTCOMES) else "2",
                    "seriousnessdeath": "1" if "DE" in ocodes else "",
                    "seriousnesshospitalization": "1" if "HO" in ocodes else "",
                    "patient": {
                        "patientonsetage": drow.get("age", ""),
                        "patientonsetageunit": AGE_UNIT_MAP.get(age_cod, age_cod),
                        "patientsex": sex_code,
                        "drug": drug_rows,
                        "reaction": [{"reactionmeddrapt": pt} for pt in reac.get(pid, [])],
                    },
                }
            )

    max_dt = max((str(r["receivedate"]) for r in records if len(str(r["receivedate"])) == 8), default="")
    intrinsic = {
        "ibd_thiopurine_no_ust_report_level_events": thio_no_ust_rl[0],
        "ibd_thiopurine_no_ust_report_level_total": thio_no_ust_rl[1],
        "ibd_thiopurine_no_ust_report_level_pct": round(100.0 * thio_no_ust_rl[0] / thio_no_ust_rl[1], 2) if thio_no_ust_rl[1] else 0.0,
        "ibd_thiopurine_no_any_il23_report_level_events": thio_no_any_rl[0],
        "ibd_thiopurine_no_any_il23_report_level_total": thio_no_any_rl[1],
        "ibd_thiopurine_no_any_il23_report_level_pct": round(100.0 * thio_no_any_rl[0] / thio_no_any_rl[1], 2) if thio_no_any_rl[1] else 0.0,
        "ibd_thiopurine_no_ust_drug_entry_events": thio_no_ust_de[0],
        "ibd_thiopurine_no_ust_drug_entry_total": thio_no_ust_de[1],
        "ibd_thiopurine_no_ust_drug_entry_pct": round(100.0 * thio_no_ust_de[0] / thio_no_ust_de[1], 2) if thio_no_ust_de[1] else 0.0,
    }
    print(
        f"[FAERS Pass 2] Loaded {len(records):,} globally latest deduplicated IBD/PSO cases "
        f"(deleted={len(deleted_caseids):,}, max_dt={max_dt}) | "
        f"Intrinsic IBD thiopurine (no UST): {thio_no_ust_rl[0]}/{thio_no_ust_rl[1]} "
        f"({intrinsic['ibd_thiopurine_no_ust_report_level_pct']}%, report-level) / "
        f"{thio_no_ust_de[0]}/{thio_no_ust_de[1]} ({intrinsic['ibd_thiopurine_no_ust_drug_entry_pct']}%, drug-entry)"
    )
    return records, max_dt, len(deleted_caseids), intrinsic


# ---------------------------------------------------------------------------
# 3. Demographics, Quarterly Trends, Head-to-Head Contrasts, Sensitivity & DDIs
# ---------------------------------------------------------------------------

def _in_window(rec: dict[str, Any], start_dt: str, use_init_dt: bool = False) -> bool:
    d = str(rec.get("init_fda_dt" if use_init_dt else "receivedate") or "")
    return len(d) >= 8 and d[:8] >= start_dt


def _cohort_slice(
    records: list[dict[str, Any]],
    target: str,
    ind_key: str,
    tier: str,
    start_dt: str,
    use_init_dt: bool = False,
) -> list[dict[str, Any]]:
    ind_set = mod.INDICATION_SETS[ind_key]
    return [
        r for r in records
        if _in_window(r, start_dt, use_init_dt=use_init_dt)
        and mod.record_matches_indication(r, target, ind_set, tier)
    ]


def _demographic_row(
    cohort_id: str, drug: str, ind_key: str, window_label: str, recs: list[dict[str, Any]]
) -> dict[str, Any]:
    n = len(recs)
    ages = [a for a in (mod.age_in_years(r) for r in recs) if a is not None]
    n_age = len(ages)
    n_fem = sum(1 for r in recs if (r.get("patient") or {}).get("patientsex") == "2")
    n_male = sum(1 for r in recs if (r.get("patient") or {}).get("patientsex") == "1")
    n_sex_known = n_fem + n_male
    n_us = sum(1 for r in recs if str(r.get("occurcountry") or "").upper() == "US")
    n_jp = sum(1 for r in recs if str(r.get("occurcountry") or "").upper() == "JP")
    n_eu = sum(1 for r in recs if str(r.get("occurcountry") or "").upper() in EUROPEAN_COUNTRIES)
    n_other = n - n_us - n_jp - n_eu
    n_hp = sum(1 for r in recs if str(r.get("occp_cod") or "").upper() in HP_OCCP_CODES)
    n_cn = sum(1 for r in recs if str(r.get("occp_cod") or "").upper() == "CN")
    n_ser = sum(1 for r in recs if str(r.get("serious") or "") == "1")
    n_hosp = sum(1 for r in recs if str(r.get("seriousnesshospitalization") or "") == "1")
    n_death = sum(1 for r in recs if str(r.get("seriousnessdeath") or "") == "1")
    n_bio = 0
    if drug == "USTEKINUMAB":
        for r in recs:
            if any(mod.drug_entry_is_ustekinumab_biosimilar(d) for d in (r.get("patient") or {}).get("drug") or []):
                n_bio += 1
    arr = np.array(ages, dtype=float)
    return {
        "cohort_id": cohort_id,
        "drug": drug,
        "indication": ind_key,
        "window": window_label,
        "n_cases": n,
        "n_ustekinumab_biosimilar": n_bio,
        "pct_ustekinumab_biosimilar": round(100.0 * n_bio / n, 2) if (n and drug == "USTEKINUMAB") else 0.0,
        "median_age_yr": round(float(np.median(arr)), 1) if n_age else np.nan,
        "age_iqr_low": round(float(np.percentile(arr, 25)), 1) if n_age else np.nan,
        "age_iqr_high": round(float(np.percentile(arr, 75)), 1) if n_age else np.nan,
        "pct_age_missing": round(100.0 * (n - n_age) / n, 1) if n else np.nan,
        "pct_female_of_known": round(100.0 * n_fem / n_sex_known, 1) if n_sex_known else np.nan,
        "pct_hp_reporter": round(100.0 * n_hp / n, 1) if n else np.nan,
        "pct_consumer_reporter": round(100.0 * n_cn / n, 1) if n else np.nan,
        "pct_us": round(100.0 * n_us / n, 1) if n else np.nan,
        "pct_eu": round(100.0 * n_eu / n, 1) if n else np.nan,
        "pct_jp": round(100.0 * n_jp / n, 1) if n else np.nan,
        "pct_other_non_us": round(100.0 * n_other / n, 1) if n else np.nan,
        "pct_serious": round(100.0 * n_ser / n, 1) if n else np.nan,
        "pct_hospitalized": round(100.0 * n_hosp / n, 1) if n else np.nan,
        "n_deaths": n_death,
        "pct_death": round(100.0 * n_death / n, 2) if n else np.nan,
    }


def _region_bucket(rec: dict[str, Any]) -> str:
    c = str(rec.get("occurcountry") or "").upper()
    if c == "US":
        return "US"
    if c == "JP":
        return "JP"
    if c in EUROPEAN_COUNTRIES:
        return "EU"
    return "Other"


def _reporter_bucket(rec: dict[str, Any]) -> str:
    oc = str(rec.get("occp_cod") or "").upper()
    if oc in HP_OCCP_CODES:
        return "HP"
    if oc == "CN":
        return "CN"
    return "UNK"


def _filter_stratum(recs: list[dict[str, Any]], stratum: str) -> list[dict[str, Any]]:
    if stratum == "Global":
        return recs
    if stratum == "US_only":
        return [r for r in recs if str(r.get("occurcountry") or "").upper() == "US"]
    if stratum == "Age_ge_60":
        return [r for r in recs if (mod.age_in_years(r) or -1.0) >= 60.0]
    if stratum == "Serious_only":
        return [r for r in recs if str(r.get("serious") or "") == "1"]
    if stratum == "Non_Literature_Only":
        return [r for r in recs if not str(r.get("lit_ref") or "").strip()]
    if stratum == "HCP_Reporter_Only":
        return [r for r in recs if str(r.get("occp_cod") or "").upper() in HP_OCCP_CODES]
    if stratum == "Consumer_Reporter_Only":
        return [r for r in recs if str(r.get("occp_cod") or "").upper() == "CN"]
    if stratum.startswith("Region_"):
        want = stratum.split("_", 1)[1]
        return [r for r in recs if _region_bucket(r) == want]
    raise ValueError(f"Unknown stratum: {stratum}")


def _audit_uc_hepatic_cases(
    records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, set[str], set[str], dict[str, Any]]:
    """Programmatically audit every hepatic_broad_comp case across UC cohorts
    (UC_MIRI, UC_GUS_POSTLAUNCH, UC_RISA, UC_UST), identifying FAERS-paper echo
    duplicates (e.g. Choi JG), case-report echoes (e.g. Herman T), short-window
    identical multi-case triplicates (EU 30M liver transplant), and acetaminophen
    secondary-suspect confounding."""
    hep_ep = mod.ENDPOINT_BY_ID["hepatic_broad_comp"]
    dili_ep = mod.ENDPOINT_BY_ID["dili_pt"]
    hep_pts_set = hep_ep["pts"]
    hepatotoxin_toks = (
        "ACETAMINOPHEN", "PARACETAMOL", "CALONAL", "TYLENOL",
        "AZATHIOPRINE", "MERCAPTOPURINE", "METHOTREXATE", "ISONIAZID", "AMOXICILLIN",
    )

    cohorts = [
        ("UC_MIRI", "MIRIKIZUMAB", FULL_START),
        ("UC_GUS_POST", "GUSELKUMAB", TREMFYA_UC_START),
        ("UC_RISA", "RISANKIZUMAB", FULL_START),
        ("UC_UST", "USTEKINUMAB", FULL_START),
    ]
    all_rows: list[dict[str, Any]] = []
    miri_echo_cids: set[str] = set()
    miri_apap_cids: set[str] = set()
    summary_info: dict[str, Any] = {}

    for coh_lbl, drg, sdt in cohorts:
        sl = _cohort_slice(records, drg, "UC", "drug_entry_indication", sdt)
        hep_cases = [r for r in sl if mod.record_matches_endpoint(r, hep_ep)]
        # Sort chronologically by (receivedate, caseid) so earliest report is the canonical anchor
        hep_cases.sort(key=lambda r: (str(r.get("receivedate") or "99999999"), str(r.get("safetyreportid") or "")))

        seen_anchors: list[dict[str, Any]] = []
        coh_rows: list[dict[str, Any]] = []
        for r in hep_cases:
            cid = str(r["safetyreportid"])
            fdt = str(r.get("receivedate") or "")
            ctry = str(r.get("occurcountry") or "").upper()
            reg = _region_bucket(r)
            age_v = mod.age_in_years(r)
            age_rd = int(round(age_v)) if age_v is not None else None
            sex_c = (r.get("patient") or {}).get("patientsex", "0")
            sex_lbl = "M" if sex_c == "1" else ("F" if sex_c == "2" else "UNK")
            ser = str(r.get("serious") or "") == "1"
            hosp = str(r.get("seriousnesshospitalization") or "") == "1"
            ocodes = ",".join(r.get("outc_codes") or [])
            lit = str(r.get("lit_ref") or "").strip()
            mfr = str(r.get("mfr_sndr") or "").strip()
            occp = str(r.get("occp_cod") or "").upper()
            all_pts = {mod.norm_ind(x.get("reactionmeddrapt")) for x in (r.get("patient") or {}).get("reaction") or []}
            h_pts = sorted(all_pts & hep_pts_set)
            is_dili = mod.record_matches_endpoint(r, dili_ep)

            # Check concomitant / secondary-suspect hepatotoxins
            conc_hep: list[str] = []
            is_apap_ss = False
            for d in (r.get("patient") or {}).get("drug") or []:
                blob = f"{d.get('medicinalproduct', '')} {' '.join((d.get('openfda') or {}).get('generic_name') or [])}".upper()
                role = str(d.get("role_cod") or "").upper()
                for tok in hepatotoxin_toks:
                    if tok in blob:
                        tag = f"{tok}({role or 'C'})"
                        if tag not in conc_hep:
                            conc_hep.append(tag)
                        if tok in {"ACETAMINOPHEN", "PARACETAMOL", "CALONAL", "TYLENOL"} and role in {"SS", "PS", "I"}:
                            is_apap_ss = True

            # Programmatic echo-duplicate detection against earlier canonical cases in the same UC cohort
            is_echo = False
            echo_reason = ""
            echo_group = cid
            for anc in seen_anchors:
                same_age_sex = (
                    age_rd is not None
                    and anc["age_rd"] is not None
                    and abs(age_rd - anc["age_rd"]) <= 1
                    and sex_lbl == anc["sex_lbl"]
                    and sex_lbl != "UNK"
                )
                pt_overlap = bool(set(h_pts) & set(anc["h_pts"]))
                same_ctry = bool(ctry and ctry == anc["ctry"])
                same_reg = bool(reg == anc["reg"])

                # 1. Published FAERS-paper re-ingestion echo (e.g. Choi JG Post-Marketing FAERS paper)
                if lit and re.search(r"(choi\s+jg|faers|post[- ]?mar|pharmacovigilance)", lit, re.I):
                    if same_ctry and same_age_sex and pt_overlap:
                        is_echo = True
                        echo_reason = f"FAERS_paper_reingestion_echo_of_{anc['cid']}"
                        echo_group = anc["cid"]
                        break
                # 2. Published clinical case-report echo (e.g. Herman T case report matching earlier spontaneous report)
                if lit and same_ctry and same_age_sex and pt_overlap:
                    is_echo = True
                    echo_reason = f"case_report_echo_of_{anc['cid']}"
                    echo_group = anc["cid"]
                    break
                # 3. Short-window (<=7 days) identical demographic + serious + overlapping hepatic PT multi-report (e.g. EU 30M liver transplant triplicate)
                if same_reg and same_age_sex and pt_overlap and ser == anc["ser"] and len(fdt) == 8 and len(anc["fdt"]) == 8:
                    try:
                        import datetime as _dt
                        d0 = _dt.date(int(anc["fdt"][:4]), int(anc["fdt"][4:6]), int(anc["fdt"][6:8]))
                        d1 = _dt.date(int(fdt[:4]), int(fdt[4:6]), int(fdt[6:8]))
                        if 0 <= (d1 - d0).days <= 7 and (
                            ("LIVER TRANSPLANT" in all_pts and "LIVER TRANSPLANT" in anc["all_pts"])
                            or len(set(h_pts) & set(anc["h_pts"])) >= 2
                            or (same_ctry and occp == anc["occp"] and hosp == anc["hosp"])
                        ):
                            is_echo = True
                            echo_reason = f"short_window_multi_report_echo_of_{anc['cid']}"
                            echo_group = anc["cid"]
                            break
                    except ValueError:
                        pass

            if not is_echo:
                seen_anchors.append(
                    {
                        "cid": cid,
                        "fdt": fdt,
                        "ctry": ctry,
                        "reg": reg,
                        "age_rd": age_rd,
                        "sex_lbl": sex_lbl,
                        "ser": ser,
                        "hosp": hosp,
                        "occp": occp,
                        "h_pts": h_pts,
                        "all_pts": all_pts,
                    }
                )
            elif coh_lbl == "UC_MIRI":
                miri_echo_cids.add(cid)

            if coh_lbl == "UC_MIRI" and is_dili and is_apap_ss:
                miri_apap_cids.add(cid)

            row_d = {
                "cohort": coh_lbl,
                "caseid": cid,
                "quarter": r.get("quarter", ""),
                "fda_dt": fdt,
                "country": ctry,
                "region": reg,
                "occp_cod": occp,
                "age_yr": round(age_v, 1) if age_v is not None else np.nan,
                "sex": sex_lbl,
                "serious": ser,
                "hospitalized": hosp,
                "outcomes": ocodes,
                "dili_pt": is_dili,
                "hepatic_pts": "; ".join(h_pts),
                "lit_ref": lit[:140],
                "mfr_sndr": mfr[:60],
                "echo_group": echo_group,
                "is_echo_duplicate": is_echo,
                "echo_reason": echo_reason,
                "acetaminophen_secondary_suspect": is_apap_ss,
                "concomitant_hepatotoxins": "; ".join(conc_hep),
            }
            coh_rows.append(row_d)
            all_rows.append(row_d)

        if coh_lbl == "UC_GUS_POST":
            ser_rows = [x for x in coh_rows if x["serious"]]
            pt_counts: dict[str, int] = {}
            for x in ser_rows:
                for p in x["hepatic_pts"].split("; "):
                    if p:
                        pt_counts[p] = pt_counts.get(p, 0) + 1
            summary_info["uc_gus_postlaunch_broad_hepatic_n"] = len(coh_rows)
            summary_info["uc_gus_postlaunch_serious_hepatic_n"] = len(ser_rows)
            summary_info["uc_gus_postlaunch_hospitalized_hepatic_n"] = sum(1 for x in ser_rows if x["hospitalized"])
            summary_info["uc_gus_postlaunch_serious_hepatic_pts"] = dict(sorted(pt_counts.items(), key=lambda kv: -kv[1]))
        elif coh_lbl == "UC_MIRI":
            dili_rows = [x for x in coh_rows if x["dili_pt"]]
            summary_info["uc_miri_broad_hepatic_raw_n"] = len(coh_rows)
            summary_info["uc_miri_echo_duplicates_n"] = len(miri_echo_cids)
            summary_info["uc_miri_echo_caseids"] = sorted(miri_echo_cids)
            summary_info["uc_miri_dili_raw_n"] = len(dili_rows)
            summary_info["uc_miri_dili_echo_caseids"] = sorted(x["caseid"] for x in dili_rows if x["is_echo_duplicate"])
            summary_info["uc_miri_dili_apap_caseids"] = sorted(miri_apap_cids)
            summary_info["uc_miri_dili_hospitalized_n"] = sum(1 for x in dili_rows if x["hospitalized"])
        elif coh_lbl == "UC_RISA":
            dili_rows = [x for x in coh_rows if x["dili_pt"]]
            summary_info["uc_risa_dili_hospitalized_n"] = sum(1 for x in dili_rows if x["hospitalized"])
            summary_info["uc_risa_dili_raw_n"] = len(dili_rows)
        elif coh_lbl == "UC_UST":
            dili_rows = [x for x in coh_rows if x["dili_pt"]]
            summary_info["uc_ust_dili_hospitalized_n"] = sum(1 for x in dili_rows if x["hospitalized"])
            summary_info["uc_ust_dili_raw_n"] = len(dili_rows)

    df_audit = pd.DataFrame(all_rows)
    df_audit.to_csv(RESULTS / "faers_uc_hepatic_case_audit.csv", index=False)
    print(
        f"[FAERS Audit] Exported {len(df_audit)} UC hepatic cases | "
        f"UC_MIRI echoes={len(miri_echo_cids)} ({sorted(miri_echo_cids)}) | "
        f"UC_GUS_POST serious hepatic={summary_info.get('uc_gus_postlaunch_serious_hepatic_n')}"
    )
    return df_audit, miri_echo_cids, miri_apap_cids, summary_info


def run_faers_analysis(
    records: list[dict[str, Any]], max_dt: str, deleted_n: int, intrinsic: dict[str, Any]
) -> None:
    # 1. Cohort demographics
    demo_specs = [
        ("IBD_RISA_2024Q3_2026Q3", "RISANKIZUMAB", "IBD", "2024Q3-2026Q3", FULL_START),
        ("IBD_GUS_2024Q3_2026Q3", "GUSELKUMAB", "IBD", "2024-09-11 to 2026Q3", TREMFYA_UC_START),
        ("IBD_MIRI_2024Q3_2026Q3", "MIRIKIZUMAB", "IBD", "2024Q3-2026Q3", FULL_START),
        ("IBD_UST_2024Q3_2026Q3", "USTEKINUMAB", "IBD", "2024Q3-2026Q3", FULL_START),
        ("UC_MIRI_2024Q3_2026Q3", "MIRIKIZUMAB", "UC", "2024Q3-2026Q3", FULL_START),
        ("UC_RISA_2024Q3_2026Q3", "RISANKIZUMAB", "UC", "2024Q3-2026Q3", FULL_START),
        ("UC_GUS_POSTLAUNCH", "GUSELKUMAB", "UC", "2024-09-11 to 2026Q3", TREMFYA_UC_START),
        ("UC_UST_2024Q3_2026Q3", "USTEKINUMAB", "UC", "2024Q3-2026Q3", FULL_START),
        ("CD_RISA_2024Q3_2026Q3", "RISANKIZUMAB", "CD", "2024Q3-2026Q3", FULL_START),
        ("CD_UST_2024Q3_2026Q3", "USTEKINUMAB", "CD", "2024Q3-2026Q3", FULL_START),
        ("CD_MIRI_POSTLAUNCH", "MIRIKIZUMAB", "CD", "2025-01-15 to 2026Q3", OMVOH_CD_START),
        ("CD_GUS_POSTLAUNCH", "GUSELKUMAB", "CD", "2025-03-20 to 2026Q3", TREMFYA_CD_START),
        ("PSO_RISA_2024Q3_2026Q3", "RISANKIZUMAB", "PSO", "2024Q3-2026Q3", FULL_START),
        ("PSO_GUS_2024Q3_2026Q3", "GUSELKUMAB", "PSO", "2024Q3-2026Q3", FULL_START),
        ("PSO_TILDA_2024Q3_2026Q3", "TILDRAKIZUMAB", "PSO", "2024Q3-2026Q3", FULL_START),
        ("PSO_UST_2024Q3_2026Q3", "USTEKINUMAB", "PSO", "2024Q3-2026Q3", FULL_START),
        ("PSO_ICOTRO_2026Q2_Q3", "ICOTROKINRA", "PSO", "2026-04-01 to 2026Q3", ICOTYDE_START),
    ]
    demo_rows = []
    dur_rows = []
    for cid, drg, indk, wlbl, sdt in demo_specs:
        sl = _cohort_slice(records, drg, indk, "drug_entry_indication", sdt)
        demo_rows.append(_demographic_row(cid, drg, indk, wlbl, sl))
        dsum = mod.compute_duration_summary(sl, drg)
        dur_rows.append({"cohort_id": cid, "drug": drg, "indication": indk, "window": wlbl, **dsum})

    df_demo = pd.DataFrame(demo_rows)
    df_demo.to_csv(RESULTS / "faers_cohort_demographics.csv", index=False)
    pd.DataFrame(dur_rows).to_csv(RESULTS / "faers_duration_summary.csv", index=False)

    # 2. Quarterly reporting trends (Weber effect, 2025-2026 launch/biosimilar wave, & PsO guselkumab hepatic surge)
    q_rows = []
    for indk in ("IBD", "PSO"):
        for drg in ("RISANKIZUMAB", "GUSELKUMAB", "MIRIKIZUMAB", "TILDRAKIZUMAB", "USTEKINUMAB", "ICOTROKINRA"):
            sl = _cohort_slice(records, drg, indk, "drug_entry_indication", FULL_START)
            if not sl:
                continue
            for q in QUARTERS:
                q_sl = [r for r in sl if r["quarter"] == q]
                if not q_sl and drg in {"MIRIKIZUMAB", "TILDRAKIZUMAB", "ICOTROKINRA"}:
                    q_n, q_hep, q_bio = 0, 0, 0
                else:
                    q_n = len(q_sl)
                    q_hep = sum(1 for r in q_sl if mod.record_matches_endpoint(r, mod.ENDPOINT_BY_ID["hepatic_broad_comp"]))
                    q_bio = sum(
                        1 for r in q_sl
                        if drg == "USTEKINUMAB"
                        and any(mod.drug_entry_is_ustekinumab_biosimilar(d) for d in (r.get("patient") or {}).get("drug") or [])
                    )
                q_rows.append(
                    {
                        "indication": indk,
                        "drug": drg,
                        "quarter": q,
                        "n_cases": q_n,
                        "n_hepatic_broad": q_hep,
                        "pct_hepatic_broad": round(100.0 * q_hep / q_n, 2) if q_n else 0.0,
                        "n_biosimilar": q_bio,
                    }
                )
    pd.DataFrame(q_rows).to_csv(RESULTS / "faers_quarterly_trend.csv", index=False)

    # 3. Primary & post-launch aligned head-to-head active-comparator contrasts (disjoint caseids!)
    comparisons = [
        ("IBD_IL23P19_vs_UST", "IBD: Selective IL-23p19 vs Shared IL-12/23p40 (UST)", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "2024Q3-2026Q3"),
        ("IBD_RISA_vs_UST", "IBD: Risankizumab vs Ustekinumab", "RISANKIZUMAB", "USTEKINUMAB", "IBD", FULL_START, "2024Q3-2026Q3"),
        ("UC_MIRI_vs_UST", "UC: Mirikizumab vs Ustekinumab", "MIRIKIZUMAB", "USTEKINUMAB", "UC", FULL_START, "2024Q3-2026Q3"),
        ("UC_MIRI_vs_RISA", "UC: Mirikizumab vs Risankizumab", "MIRIKIZUMAB", "RISANKIZUMAB", "UC", FULL_START, "2024Q3-2026Q3"),
        ("UC_RISA_vs_UST", "UC: Risankizumab vs Ustekinumab", "RISANKIZUMAB", "USTEKINUMAB", "UC", FULL_START, "2024Q3-2026Q3"),
        ("UC_GUS_vs_UST_POSTLAUNCH", "UC (>=2024-09-11): Guselkumab vs Ustekinumab", "GUSELKUMAB", "USTEKINUMAB", "UC", TREMFYA_UC_START, "2024-09-11_to_2026Q3"),
        ("UC_GUS_vs_RISA_POSTLAUNCH", "UC (>=2024-09-11): Guselkumab vs Risankizumab", "GUSELKUMAB", "RISANKIZUMAB", "UC", TREMFYA_UC_START, "2024-09-11_to_2026Q3"),
        ("UC_MIRI_vs_GUS_POSTLAUNCH", "UC (>=2024-09-11): Mirikizumab vs Guselkumab", "MIRIKIZUMAB", "GUSELKUMAB", "UC", TREMFYA_UC_START, "2024-09-11_to_2026Q3"),
        ("CD_RISA_vs_UST", "CD: Risankizumab vs Ustekinumab", "RISANKIZUMAB", "USTEKINUMAB", "CD", FULL_START, "2024Q3-2026Q3"),
        ("CD_MIRI_vs_RISA_POSTLAUNCH", "CD (>=2025-01-15): Mirikizumab vs Risankizumab", "MIRIKIZUMAB", "RISANKIZUMAB", "CD", OMVOH_CD_START, "2025-01-15_to_2026Q3"),
        ("CD_GUS_vs_RISA_POSTLAUNCH", "CD (>=2025-03-20): Guselkumab vs Risankizumab", "GUSELKUMAB", "RISANKIZUMAB", "CD", TREMFYA_CD_START, "2025-03-20_to_2026Q3"),
        ("PSO_IL23P19_vs_UST", "Psoriasis: Selective IL-23p19 vs Ustekinumab", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "2024Q3-2026Q3"),
        ("PSO_RISA_vs_UST", "Psoriasis: Risankizumab vs Ustekinumab", "RISANKIZUMAB", "USTEKINUMAB", "PSO", FULL_START, "2024Q3-2026Q3"),
        ("PSO_GUS_vs_UST", "Psoriasis: Guselkumab vs Ustekinumab", "GUSELKUMAB", "USTEKINUMAB", "PSO", FULL_START, "2024Q3-2026Q3"),
        ("PSO_TILDA_vs_UST", "Psoriasis: Tildrakizumab vs Ustekinumab", "TILDRAKIZUMAB", "USTEKINUMAB", "PSO", FULL_START, "2024Q3-2026Q3"),
        ("PSO_ICOTRO_vs_RISA_2026", "Psoriasis (2026Q2-Q3): Oral Icotrokinra vs Risankizumab", "ICOTROKINRA", "RISANKIZUMAB", "PSO", ICOTYDE_START, "2026Q2-2026Q3"),
        ("PSO_ICOTRO_vs_GUS_2026", "Psoriasis (2026Q2-Q3): Oral Icotrokinra vs Guselkumab", "ICOTROKINRA", "GUSELKUMAB", "PSO", ICOTYDE_START, "2026Q2-2026Q3"),
        ("PSO_ICOTRO_vs_UST_2026", "Psoriasis (2026Q2-Q3): Oral Icotrokinra vs Ustekinumab", "ICOTROKINRA", "USTEKINUMAB", "PSO", ICOTYDE_START, "2026Q2-2026Q3"),
    ]

    h2h_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []
    for comp_id, clbl, da, db, indk, sdt, wlbl in comparisons:
        for tier in ("drug_entry_indication", "report_level_indication", "drug_entry_suspect_char1"):
            ra_raw = _cohort_slice(records, da, indk, tier, sdt)
            rb_raw = _cohort_slice(records, db, indk, tier, sdt)
            ra, rb, n_ov = mod.drop_overlap(ra_raw, rb_raw)
            stratum_rows.append(
                {
                    "comparison_id": comp_id,
                    "indication": indk,
                    "indication_tier": tier,
                    "window": wlbl,
                    "drug_a": da,
                    "drug_b": db,
                    "n_a_raw": len(ra_raw),
                    "n_b_raw": len(rb_raw),
                    "n_overlap_dropped": n_ov,
                    "n_a_disjoint": len(ra),
                    "n_b_disjoint": len(rb),
                }
            )
            h2h_rows.extend(mod.run_pairwise_endpoints(comp_id, clbl, da, db, ra, rb, tier, wlbl))

    df_h2h = mod.bh_adjust_endpoints(pd.DataFrame(h2h_rows))
    df_h2h.to_csv(RESULTS / "faers_head_to_head_endpoints.csv", index=False)
    pd.DataFrame(stratum_rows).to_csv(RESULTS / "faers_stratum_summary.csv", index=False)

    # 3b. Programmatic UC Hepatic Case-Level Echo Audit & UC_GUS Serious Audit
    _, miri_echo_cids, miri_apap_cids, uc_audit_summary = _audit_uc_hepatic_cases(records)

    # Audit IBD Active TB/NTM literature share & IBD UST PRES duplicate NEMO infant case
    ibd_p19_raw, ibd_ust_raw, _ = mod.drop_overlap(
        _cohort_slice(records, "IL23P19_IBD_CLASS", "IBD", "drug_entry_indication", FULL_START),
        _cohort_slice(records, "USTEKINUMAB", "IBD", "drug_entry_indication", FULL_START),
    )
    tb_ep = mod.ENDPOINT_BY_ID["active_tb_ntm_strict_comp"]
    p19_tb_cases = [r for r in ibd_p19_raw if mod.record_matches_endpoint(r, tb_ep)]
    ust_tb_cases = [r for r in ibd_ust_raw if mod.record_matches_endpoint(r, tb_ep)]
    uc_audit_summary["ibd_p19_active_tb_lit_n"] = sum(1 for r in p19_tb_cases if str(r.get("lit_ref") or "").strip())
    uc_audit_summary["ibd_p19_active_tb_n"] = len(p19_tb_cases)
    uc_audit_summary["ibd_ust_active_tb_lit_n"] = sum(1 for r in ust_tb_cases if str(r.get("lit_ref") or "").strip())
    uc_audit_summary["ibd_ust_active_tb_n"] = len(ust_tb_cases)
    co_imm_toks = (
        "PREDNISONE", "PREDNISOLONE", "METHYLPREDNISOLONE", "BUDESONIDE", "HYDROCORTISONE", "DEXAMETHASONE",
        "INFLIXIMAB", "ADALIMUMAB", "CERTOLIZUMAB", "GOLIMUMAB", "AZATHIOPRINE", "MERCAPTOPURINE", "METHOTREXATE",
    )
    uc_audit_summary["ibd_ust_active_tb_coimm_n"] = sum(1 for r in ust_tb_cases if mod.record_has_codrug(r, co_imm_toks))

    pres_ep = mod.ENDPOINT_BY_ID["pres_comp"]
    ust_pres_cases = [r for r in ibd_ust_raw if mod.record_matches_endpoint(r, pres_ep)]
    pres_lit_dups: set[str] = set()
    seen_pres_lit: dict[tuple[str, str], str] = {}
    for r in sorted(ust_pres_cases, key=lambda x: str(x["safetyreportid"])):
        lit = str(r.get("lit_ref") or "").strip()
        if lit:
            lit_norm = re.sub(r"[^a-z0-9]+", "", lit.lower())[:40]
            sex_c = str((r.get("patient") or {}).get("patientsex") or "")
            key_p = (sex_c, lit_norm)
            if key_p in seen_pres_lit:
                pres_lit_dups.add(str(r["safetyreportid"]))
            else:
                seen_pres_lit[key_p] = str(r["safetyreportid"])
    uc_audit_summary["ust_ibd_pres_n"] = len(ust_pres_cases)
    uc_audit_summary["ust_ibd_pres_lit_echo_caseids"] = sorted(pres_lit_dups)

    # Audit Icotrokinra 2026Q2-Q3 reporter provenance & hepatic/zoster cases
    ico_sl = _cohort_slice(records, "ICOTROKINRA", "PSO", "drug_entry_indication", ICOTYDE_START)
    ico_hep_cases = [r for r in ico_sl if mod.record_matches_endpoint(r, mod.ENDPOINT_BY_ID["hepatic_broad_comp"])]
    ico_zost_cases = [r for r in ico_sl if mod.record_matches_endpoint(r, mod.ENDPOINT_BY_ID["herpes_zoster_pt"])]
    uc_audit_summary["ico_pso_n"] = len(ico_sl)
    uc_audit_summary["ico_pso_hcp_n"] = sum(1 for r in ico_sl if str(r.get("occp_cod") or "").upper() in HP_OCCP_CODES)
    uc_audit_summary["ico_pso_consumer_n"] = sum(1 for r in ico_sl if str(r.get("occp_cod") or "").upper() == "CN")
    uc_audit_summary["ico_pso_hepatic_n"] = len(ico_hep_cases)
    uc_audit_summary["ico_pso_hepatic_serious_n"] = sum(1 for r in ico_hep_cases if str(r.get("serious") or "") == "1")
    uc_audit_summary["ico_pso_zoster_n"] = len(ico_zost_cases)
    uc_audit_summary["ico_pso_zoster_hcp_n"] = sum(1 for r in ico_zost_cases if str(r.get("occp_cod") or "").upper() in HP_OCCP_CODES)

    # 4. Pre-specified Sensitivity Audit + Mantel-Haenszel (Region, Reporter, Region x Serious) + Non-Lit + Echo-Dedup!
    sens_specs = [
        ("UC_MIRI_vs_UST", "MIRIKIZUMAB", "USTEKINUMAB", "UC", FULL_START, "hepatic_broad_comp"),
        ("UC_MIRI_vs_UST", "MIRIKIZUMAB", "USTEKINUMAB", "UC", FULL_START, "dili_pt"),
        ("UC_MIRI_vs_RISA", "MIRIKIZUMAB", "RISANKIZUMAB", "UC", FULL_START, "hepatic_broad_comp"),
        ("UC_MIRI_vs_RISA", "MIRIKIZUMAB", "RISANKIZUMAB", "UC", FULL_START, "dili_pt"),
        ("UC_MIRI_vs_GUS_POSTLAUNCH", "MIRIKIZUMAB", "GUSELKUMAB", "UC", TREMFYA_UC_START, "hepatic_broad_comp"),
        ("UC_GUS_vs_UST_POSTLAUNCH", "GUSELKUMAB", "USTEKINUMAB", "UC", TREMFYA_UC_START, "hepatic_broad_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "tuberculosis_mycobacterial_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "active_tb_ntm_strict_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "opportunistic_fungal_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "herpes_zoster_pt"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "noninfectious_pneumonia_ild_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "pres_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "hepatic_broad_comp"),
        ("IBD_IL23P19_vs_UST", "IL23P19_IBD_CLASS", "USTEKINUMAB", "IBD", FULL_START, "fatal_outcome_death"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "tuberculosis_mycobacterial_comp"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "active_tb_ntm_strict_comp"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "noninfectious_pneumonia_ild_comp"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "nmsc_malignancy_comp"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "mace_cardiovascular_comp"),
        ("PSO_IL23P19_vs_UST", "IL23P19_PSO_CLASS", "USTEKINUMAB", "PSO", FULL_START, "fatal_outcome_death"),
        ("PSO_ICOTRO_vs_RISA_2026", "ICOTROKINRA", "RISANKIZUMAB", "PSO", ICOTYDE_START, "serious_infection_pneumonia_sepsis_comp"),
    ]
    sens_rows: list[dict[str, Any]] = []

    def _append_sens(comp_id: str, ep_id: str, strat_lbl: str, da: str, db: str, ea: int, na: int, eb: int, nb: int, st: dict[str, Any]) -> None:
        sens_rows.append(
            {
                "comparison_id": comp_id,
                "endpoint_id": ep_id,
                "sensitivity_stratum": strat_lbl,
                "drug_a": da,
                "drug_b": db,
                "n_a_events": ea,
                "n_a_total": na,
                "pct_a": round(100.0 * ea / na, 3) if na else np.nan,
                "n_b_events": eb,
                "n_b_total": nb,
                "pct_b": round(100.0 * eb / nb, 3) if nb else np.nan,
                **st,
            }
        )

    def _run_mh(ra: list[dict[str, Any]], rb: list[dict[str, Any]], ep: dict[str, Any], key_fn) -> tuple[int, int, int, int, dict[str, Any]]:
        buckets = sorted({key_fn(r) for r in ra} | {key_fn(r) for r in rb})
        tables = []
        tot_ea = tot_eb = 0
        for bk in buckets:
            sa = [r for r in ra if key_fn(r) == bk]
            sb = [r for r in rb if key_fn(r) == bk]
            ea = sum(1 for r in sa if mod.record_matches_endpoint(r, ep))
            eb = sum(1 for r in sb if mod.record_matches_endpoint(r, ep))
            tot_ea += ea
            tot_eb += eb
            tables.append((ea, len(sa) - ea, eb, len(sb) - eb))
        return tot_ea, len(ra), tot_eb, len(rb), mod.mantel_haenszel_2x2(tables)

    for comp_id, da, db, indk, sdt, ep_id in sens_specs:
        ep = mod.ENDPOINT_BY_ID[ep_id]
        ra_base, rb_base, _ = mod.drop_overlap(
            _cohort_slice(records, da, indk, "drug_entry_indication", sdt, use_init_dt=False),
            _cohort_slice(records, db, indk, "drug_entry_indication", sdt, use_init_dt=False),
        )
        # Standard subset strata
        subset_list = [
            "Global", "US_only", "Age_ge_60", "Serious_only",
            "Non_Literature_Only", "HCP_Reporter_Only", "Consumer_Reporter_Only",
        ]
        if comp_id == "IBD_IL23P19_vs_UST" and ep_id == "active_tb_ntm_strict_comp":
            subset_list.extend(["Region_US", "Region_EU", "Region_JP", "Region_Other"])

        for strat in subset_list:
            fa = _filter_stratum(ra_base, strat)
            fb = _filter_stratum(rb_base, strat)
            ea = sum(1 for r in fa if mod.record_matches_endpoint(r, ep))
            eb = sum(1 for r in fb if mod.record_matches_endpoint(r, ep))
            st = mod.safe_fisher_2x2(ea, len(fa) - ea, eb, len(fb) - eb)
            _append_sens(comp_id, ep_id, strat, da, db, ea, len(fa), eb, len(fb), st)

        # Initial-receipt date sensitivity (init_fda_dt >= window_start)
        ra_init, rb_init, _ = mod.drop_overlap(
            _cohort_slice(records, da, indk, "drug_entry_indication", sdt, use_init_dt=True),
            _cohort_slice(records, db, indk, "drug_entry_indication", sdt, use_init_dt=True),
        )
        ea_i = sum(1 for r in ra_init if mod.record_matches_endpoint(r, ep))
        eb_i = sum(1 for r in rb_init if mod.record_matches_endpoint(r, ep))
        st_i = mod.safe_fisher_2x2(ea_i, len(ra_init) - ea_i, eb_i, len(rb_init) - eb_i)
        _append_sens(comp_id, ep_id, "Init_FDA_Date_PostWindow", da, db, ea_i, len(ra_init), eb_i, len(rb_init), st_i)

        # Mantel-Haenszel pooled stratification: Region (US/EU/JP/Other), Reporter (HP/CN/UNK), Region x Seriousness
        for mh_lbl, kfn in (
            ("MH_Region_US_EU_JP_Other", _region_bucket),
            ("MH_Reporter_HP_CN_UNK", _reporter_bucket),
            ("MH_Region_x_Serious", lambda r: (_region_bucket(r), str(r.get("serious") or ""))),
        ):
            ea_m, na_m, eb_m, nb_m, st_m = _run_mh(ra_base, rb_base, ep, kfn)
            _append_sens(comp_id, ep_id, mh_lbl, da, db, ea_m, na_m, eb_m, nb_m, st_m)

        # Echo-deduplicated sensitivity for UC Mirikizumab hepatic / DILI contrasts!
        if comp_id.startswith("UC_MIRI_") and ep_id in {"hepatic_broad_comp", "dili_pt"}:
            ra_echo = [r for r in ra_base if str(r["safetyreportid"]) not in miri_echo_cids]
            for s_lbl, fa, fb in (
                ("Echo_Dedup_Global", ra_echo, rb_base),
                ("Echo_Dedup_Serious_only", _filter_stratum(ra_echo, "Serious_only"), _filter_stratum(rb_base, "Serious_only")),
                (
                    "Echo_Plus_APAP_Dedup_Global",
                    [r for r in ra_echo if str(r["safetyreportid"]) not in miri_apap_cids],
                    rb_base,
                ),
            ):
                ea_e = sum(1 for r in fa if mod.record_matches_endpoint(r, ep))
                eb_e = sum(1 for r in fb if mod.record_matches_endpoint(r, ep))
                st_e = mod.safe_fisher_2x2(ea_e, len(fa) - ea_e, eb_e, len(fb) - eb_e)
                _append_sens(comp_id, ep_id, s_lbl, da, db, ea_e, len(fa), eb_e, len(fb), st_e)

        # Echo-deduplicated sensitivity for IBD PRES (removing duplicate NEMO HSCT literature report)
        if comp_id == "IBD_IL23P19_vs_UST" and ep_id == "pres_comp":
            rb_echo = [r for r in rb_base if str(r["safetyreportid"]) not in pres_lit_dups]
            ea_e = sum(1 for r in ra_base if mod.record_matches_endpoint(r, ep))
            eb_e = sum(1 for r in rb_echo if mod.record_matches_endpoint(r, ep))
            st_e = mod.safe_fisher_2x2(ea_e, len(ra_base) - ea_e, eb_e, len(rb_echo) - eb_e)
            _append_sens(comp_id, ep_id, "Echo_Dedup_Global", da, db, ea_e, len(ra_base), eb_e, len(rb_echo), st_e)

    pd.DataFrame(sens_rows).to_csv(RESULTS / "faers_sensitivity_audit.csv", index=False)

    # 5. Indication-Restricted IBD Co-Therapy DDI Forensics + Combined Cluster+Polypharmacy (Normalized Ingredients) + Intrinsic Baseline
    ddi_rows: list[dict[str, Any]] = []
    for sc in mod.DDI_SCENARIOS:
        sdt, indk = sc["window"]
        base = _cohort_slice(records, sc["index_drug"], indk, "drug_entry_indication", sdt)
        ep = mod.ENDPOINT_BY_ID[sc["event_id"]]
        exp_recs = [r for r in base if mod.record_has_codrug(r, sc["codrug_generics"])]
        unexp_recs = [r for r in base if not mod.record_has_codrug(r, sc["codrug_generics"])]

        a = sum(1 for r in exp_recs if mod.record_matches_endpoint(r, ep))
        b = len(exp_recs) - a
        c = sum(1 for r in unexp_recs if mod.record_matches_endpoint(r, ep))
        d = len(unexp_recs) - c
        st = mod.safe_fisher_2x2(a, b, c, d)

        # Normalized-ingredient >=2-drug polypharmacy restriction applied cleanly to BOTH arms!
        exp_poly = [r for r in exp_recs if mod.count_distinct_active_ingredients(r) >= 2]
        unexp_poly = [r for r in unexp_recs if mod.count_distinct_active_ingredients(r) >= 2]
        a_p = sum(1 for r in exp_poly if mod.record_matches_endpoint(r, ep))
        c_p = sum(1 for r in unexp_poly if mod.record_matches_endpoint(r, ep))
        st_p = mod.safe_fisher_2x2(a_p, len(exp_poly) - a_p, c_p, len(unexp_poly) - c_p)

        # Union-find patient-cluster deduplication on exposed arm (vs crude unexposed, vs poly unexposed, AND both-arms clustered polypharmacy!)
        cl_exp = mod.deduplicate_patient_clusters(exp_poly, ep)
        cl_unexp_poly = mod.deduplicate_patient_clusters(unexp_poly, ep)
        st_cl = mod.safe_fisher_2x2(cl_exp["a_clusters"], cl_exp["n_clusters"] - cl_exp["a_clusters"], c, d)
        st_cl_vs_poly = mod.safe_fisher_2x2(
            cl_exp["a_clusters"], cl_exp["n_clusters"] - cl_exp["a_clusters"], c_p, len(unexp_poly) - c_p
        )
        st_comb = mod.safe_fisher_2x2(
            cl_exp["a_clusters"],
            cl_exp["n_clusters"] - cl_exp["a_clusters"],
            cl_unexp_poly["a_clusters"],
            cl_unexp_poly["n_clusters"] - cl_unexp_poly["a_clusters"],
        )

        # Serious-only DDI sensitivity
        exp_s = _filter_stratum(exp_recs, "Serious_only")
        unexp_s = _filter_stratum(unexp_recs, "Serious_only")
        a_s = sum(1 for r in exp_s if mod.record_matches_endpoint(r, ep))
        c_s = sum(1 for r in unexp_s if mod.record_matches_endpoint(r, ep))
        st_s = mod.safe_fisher_2x2(a_s, len(exp_s) - a_s, c_s, len(unexp_s) - c_s)

        is_thio_hep = sc["ddi_id"] in {"DDI_UST_THIOPURINE_HEPATIC", "DDI_IL23P19_THIOPURINE_HEPATIC"}
        ddi_rows.append(
            {
                "ddi_id": sc["ddi_id"],
                "index_drug": sc["index_drug"],
                "indication": indk,
                "codrug_label": sc["codrug_label"],
                "endpoint_id": sc["event_id"],
                "endpoint_label": ep["label"],
                "negative_control": sc["negative_control"],
                "n_exposed_events": a,
                "n_exposed_total": len(exp_recs),
                "pct_exposed": round(100.0 * a / len(exp_recs), 3) if exp_recs else np.nan,
                "n_unexposed_events": c,
                "n_unexposed_total": len(unexp_recs),
                "pct_unexposed": round(100.0 * c / len(unexp_recs), 3) if unexp_recs else np.nan,
                "or_reported": st["or_reported"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "fisher_p": st["fisher_p"],
                "or_method": st["or_method"],
                "n_exp_poly_events": a_p,
                "n_exp_poly_total": len(exp_poly),
                "n_unexp_poly_events": c_p,
                "n_unexp_poly_total": len(unexp_poly),
                "pct_unexp_poly": round(100.0 * c_p / len(unexp_poly), 3) if unexp_poly else np.nan,
                "poly_or": st_p["or_reported"],
                "poly_ci95_low": st_p["ci95_low"],
                "poly_ci95_high": st_p["ci95_high"],
                "poly_fisher_p": st_p["fisher_p"],
                "exposed_clusters": cl_exp["n_clusters"],
                "exposed_event_clusters": cl_exp["a_clusters"],
                "exposed_collapsed": cl_exp["n_collapsed"],
                "pct_exposed_clustered": round(100.0 * cl_exp["a_clusters"] / cl_exp["n_clusters"], 3) if cl_exp["n_clusters"] else np.nan,
                "unexp_poly_clusters": cl_unexp_poly["n_clusters"],
                "unexp_poly_event_clusters": cl_unexp_poly["a_clusters"],
                "cluster_or": st_cl["or_reported"],
                "cluster_ci95_low": st_cl["ci95_low"],
                "cluster_ci95_high": st_cl["ci95_high"],
                "cluster_fisher_p": st_cl["fisher_p"],
                "cluster_vs_poly_or": st_cl_vs_poly["or_reported"],
                "cluster_vs_poly_ci95_low": st_cl_vs_poly["ci95_low"],
                "cluster_vs_poly_ci95_high": st_cl_vs_poly["ci95_high"],
                "cluster_vs_poly_p": st_cl_vs_poly["fisher_p"],
                "combined_cluster_poly_or": st_comb["or_reported"],
                "combined_cluster_poly_ci95_low": st_comb["ci95_low"],
                "combined_cluster_poly_ci95_high": st_comb["ci95_high"],
                "combined_cluster_poly_p": st_comb["fisher_p"],
                "serious_or": st_s["or_reported"],
                "serious_fisher_p": st_s["fisher_p"],
                "intrinsic_codrug_events": intrinsic["ibd_thiopurine_no_ust_report_level_events"] if is_thio_hep else np.nan,
                "intrinsic_codrug_total": intrinsic["ibd_thiopurine_no_ust_report_level_total"] if is_thio_hep else np.nan,
                "intrinsic_codrug_pct": intrinsic["ibd_thiopurine_no_ust_report_level_pct"] if is_thio_hep else np.nan,
                "label_anchor": sc["label_anchor"],
            }
        )
    df_ddi = pd.DataFrame(ddi_rows)
    mask_p = df_ddi["fisher_p"].notna() & np.isfinite(df_ddi["fisher_p"].astype(float))
    _, q_ddi, _, _ = multipletests(df_ddi.loc[mask_p, "fisher_p"].astype(float), method="fdr_bh")
    df_ddi["fdr_bh"] = np.nan
    df_ddi.loc[mask_p, "fdr_bh"] = q_ddi
    df_ddi.to_csv(RESULTS / "faers_ddi_forensics.csv", index=False)

    # 6. Summary JSON
    summary = {
        "quarters": QUARTERS,
        "max_fda_date": max_dt,
        "deleted_caseids_applied": deleted_n,
        "total_dedup_il23_ibd_pso_cases": len(records),
        "n_comparisons": len(comparisons),
        "n_ddi_scenarios": len(ddi_rows),
        "cohort_counts_drug_entry": {
            row["cohort_id"]: int(row["n_cases"]) for row in demo_rows
        },
        **intrinsic,
        **uc_audit_summary,
    }
    (RESULTS / "faers_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[FAERS] Completed all head-to-head, MH sensitivity, UC echo audit, quarterly trend, duration, and combined DDI tables.")


def main() -> None:
    audit_dailymed_labels()
    records, max_dt, del_n, intrinsic = load_faers_quarters()
    run_faers_analysis(records, max_dt, del_n, intrinsic)
    print("[DONE] 02b_faers_ascii_and_dailymed.py completed successfully.")


if __name__ == "__main__":
    main()
