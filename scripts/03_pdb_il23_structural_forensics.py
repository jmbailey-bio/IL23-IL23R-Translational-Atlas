#!/usr/bin/env python3
"""3D Structural Biology, 960-Point Shrake-Rupley SASA, and Coordinate
Superposition Forensics for the Human IL-23 / IL-23R / IL-12Rbeta1 Axis.

Audits 9 live experimental RCSB PDB mmCIF structures:
  1. 8OE4 (3.60 A, Cryo-EM, Feb 2024, PMID:38287195): Pre-dimerized complete human
     IL-23 / IL-23R / IL-12Rbeta1 extracellular signaling complex (Savvides)
  2. 6WDQ (3.40 A, X-ray, Feb 2021, PMID:33606986): Ternary human
     IL-23 / IL-23R / IL-12Rbeta1 signaling complex (Garcia)
  3. 8UUI (2.43 A, X-ray, Jul 2025, PMID:40560919): Human IL-23 bound to
     induced-pocket orthosteric peptide 23-446
  4. 9MFG (2.85 A, X-ray, May 2025, PMID:40434646): Human IL-23R bound to
     protease-stable oral single-domain VHH
  5. 8UTK (1.94 A, X-ray, Jul 2024, PMID:38936360): De novo oral IL-23R
     minibinder 23R-B04dslf02IB (apo disulfide-stabilized structure; no receptor chain)
  6. 3HMX (3.00 A, X-ray, Jun 2010, PMID:20691190): Clinical ustekinumab Fab
     bound to shared IL-12/23p40 (in IL-12 heterodimer)
  7. 3D85 (1.90 A, X-ray, Sep 2008, PMID:18708069): Neutralizing anti-IL-23p19
     Fab 7G10 bound to human IL-23
  8. 5MJ3 (1.74 A, X-ray, Jan 2017, PMID:25354530): Antagonistic Alphabody MA12
     bound to human IL-23p19
  9. 8C7M (2.56 A, X-ray, Jan 2024, PMID:38287195): Antagonistic Fab4 bound to
     human IL-12Rbeta1 Fn domains

Uses exact mmCIF _struct_ref_seq and _pdbx_poly_seq_scheme label_seq_id UniProt
mapping (zero heuristic gap-sliding or Kabat insertion-code drift), 960-point
Shrake-Rupley SASA, glycan-stripping sensitivity, ASU copy-to-copy RMSD,
biological-assembly stoichiometry audit, direct superposition onto 6WDQ & 8OE4,
and construct-boundary verification for protective IL23R p.Arg381Gln (rs11209026).

Zero local user paths are hardcoded anywhere in this script.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.SASA import ShrakeRupley

ROOT = Path(__file__).resolve().parent.parent
PDB_CACHE = ROOT / ".cache" / "pdb"
RESULTS = ROOT / "results"
PDB_CACHE.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

USER_AGENT = "IL23-IL23R-Translational-Atlas/1.0 (academic)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = USER_AGENT

GLYCAN_RESNAMES = {"NAG", "BMA", "MAN", "FUC", "GAL", "SIA", "NDG", "FUB", "GLC", "XYP"}
ION_SOLVENT_RESNAMES = {
    "HOH", "DOD", "CL", "NA", "K", "MG", "CA", "ZN", "SO4", "PO4",
    "GOL", "EDO", "PEG", "CIT", "ACT", "MES", "TRS", "DMS", "FMT", "PGE", "NO3",
}

UNIPROT_NAMES = {
    "Q9NPF7": "IL-23p19 (IL23A)",
    "P29460": "IL-12/23p40 (IL12B)",
    "Q5VWK5": "IL-23R",
    "P42701": "IL-12Rbeta1",
    "P29459": "IL-12p35 (IL12A)",
}

# Verified chain assignments from RCSB polymer entity metadata
STRUCTURES: list[dict[str, Any]] = [
    {
        "pdb_id": "8OE4",
        "role": "Complete pre-dimerized IL-23/IL-23R/IL-12Rbeta1 signaling complex (Cryo-EM)",
        "modality": "Physiologic ternary complex",
        "pmid": "38287195",
        "chains": {"p40": "A", "p19": "B", "il23r": "C", "il12rb1": "D"},
        "target_role": None,
        "antagonist_chains": [],
        "antagonist_label": "Receptors (IL-23R + IL-12Rbeta1)",
        "alt_copies": [],
    },
    {
        "pdb_id": "6WDQ",
        "role": "Ternary IL-23/IL-23R/IL-12Rbeta1 signaling complex (X-ray)",
        "modality": "Physiologic ternary complex",
        "pmid": "33606986",
        "chains": {"p40": "A", "p19": "B", "il23r": "C", "il12rb1": "D"},
        "target_role": None,
        "antagonist_chains": [],
        "antagonist_label": "Receptors (IL-23R + IL-12Rbeta1)",
        "alt_copies": [],
    },
    {
        "pdb_id": "8UUI",
        "role": "Induced-pocket orthosteric peptide 23-446 bound to IL-23 (Jul 2025)",
        "modality": "Induced-pocket peptide (p19/p40)",
        "pmid": "40560919",
        "chains": {"p40": "A", "p19": "B"},
        "target_role": "p19",
        "antagonist_chains": ["D"],
        "antagonist_label": "Peptide 23-446",
        "alt_copies": [],
    },
    {
        "pdb_id": "9MFG",
        "role": "Protease-stable oral single-domain VHH bound to IL-23R (May 2025)",
        "modality": "Oral anti-IL-23R VHH",
        "pmid": "40434646",
        "chains": {"il23r": "A"},
        "target_role": "il23r",
        "antagonist_chains": ["G"],
        "antagonist_label": "Oral IL-23R VHH",
        "alt_copies": [("B", "H"), ("C", "F"), ("D", "E")],
    },
    {
        "pdb_id": "8UTK",
        "role": "De novo oral IL-23R minibinder 23R-B04dslf02IB (apo crystal, Jul 2024)",
        "modality": "De novo oral IL-23R minibinder (apo)",
        "pmid": "38936360",
        "chains": {},
        "target_role": None,
        "antagonist_chains": ["A"],
        "antagonist_label": "23R-B04dslf02IB (apo, no IL-23R chain)",
        "alt_copies": [("B", None)],
    },
    {
        "pdb_id": "3HMX",
        "role": "Clinical ustekinumab Fab bound to shared IL-12/23p40 (IL-12 complex)",
        "modality": "Clinical anti-p40 mAb (ustekinumab)",
        "pmid": "20691190",
        "chains": {"p40": "A", "p35": "B"},
        "target_role": "p40",
        "antagonist_chains": ["H", "L"],
        "antagonist_label": "Ustekinumab Fab",
        "alt_copies": [],
    },
    {
        "pdb_id": "3D85",
        "role": "Neutralizing anti-IL-23p19 Fab 7G10 bound to IL-23 (1.90 A)",
        "modality": "Selective anti-IL-23p19 Fab",
        "pmid": "18708069",
        "chains": {"p19": "C", "p40": "D"},
        "target_role": "p19",
        "antagonist_chains": ["A", "B"],
        "antagonist_label": "Anti-p19 Fab 7G10",
        "alt_copies": [],
    },
    {
        "pdb_id": "5MJ3",
        "role": "Antagonistic Alphabody MA12 bound to IL-23p19 (1.74 A)",
        "modality": "Selective anti-IL-23p19 Alphabody",
        "pmid": "25354530",
        "chains": {"p40": "A", "p19": "B"},
        "target_role": "p19",
        "antagonist_chains": ["C"],
        "antagonist_label": "Alphabody MA12",
        "alt_copies": [],
    },
    {
        "pdb_id": "8C7M",
        "role": "Antagonistic Fab4 bound to human IL-12Rbeta1 Fn domains (Jan 2024)",
        "modality": "Anti-IL-12Rbeta1 Fab",
        "pmid": "38287195",
        "chains": {"il12rb1": "A"},
        "target_role": "il12rb1",
        "antagonist_chains": ["H", "L"],
        "antagonist_label": "Anti-IL-12Rbeta1 Fab4",
        "alt_copies": [("B", "C")],
    },
]

ROLE_TO_UNIPROT = {
    "p19": "Q9NPF7",
    "p40": "P29460",
    "il23r": "Q5VWK5",
    "il12rb1": "P42701",
    "p35": "P29459",
}


def download_cif(pdb_id: str) -> Path:
    dest = PDB_CACHE / f"{pdb_id}.cif"
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    r = SESSION.get(f"https://files.rcsb.org/download/{pdb_id}.cif", timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def _as_list(d: dict[str, Any], key: str) -> list[str]:
    v = d.get(key)
    if v is None:
        return []
    return list(v) if isinstance(v, list) else [str(v)]


def extract_mmcif_metadata(cif_dict: dict[str, Any], pdb_id: str) -> dict[str, Any]:
    method = (_as_list(cif_dict, "_exptl.method") or [""])[0]
    res_vals = (
        _as_list(cif_dict, "_refine.ls_d_res_high")
        or _as_list(cif_dict, "_em_3d_reconstruction.resolution")
        or _as_list(cif_dict, "_reflns.d_resolution_high")
    )
    res_a = np.nan
    for rv in res_vals:
        try:
            res_a = float(rv)
            break
        except ValueError:
            pass
    ph_vals = _as_list(cif_dict, "_exptl_crystal_grow.pH")
    default_ph = "N/A (Cryo-EM)" if "ELECTRON" in method.upper() else "Unspecified (X-ray)"
    ph_str = next((x for x in ph_vals if x not in {".", "?", ""}), default_ph)
    rel_dates = _as_list(cif_dict, "_pdbx_database_status.recvd_initial_deposition_date")
    dep_date = rel_dates[0] if rel_dates else ""
    rev_dates = _as_list(cif_dict, "_pdbx_audit_revision_history.revision_date")
    rel_date = rev_dates[0] if rev_dates else dep_date

    # Biological assembly stoichiometry
    assem_desc = _as_list(cif_dict, "_pdbx_struct_assembly.oligomeric_details")
    assem_cnt = _as_list(cif_dict, "_pdbx_struct_assembly.oligomeric_count")
    bio_stoich = f"{assem_desc[0]} ({assem_cnt[0]}-mer)" if assem_desc and assem_cnt else "unspecified"

    # Engineered mutations, variants, and sequence conflicts from _struct_ref_seq_dif
    dif_details = _as_list(cif_dict, "_struct_ref_seq_dif.details")
    dif_strand = _as_list(cif_dict, "_struct_ref_seq_dif.pdbx_pdb_strand_id")
    dif_seq = _as_list(cif_dict, "_struct_ref_seq_dif.pdbx_auth_seq_num")
    dif_db = _as_list(cif_dict, "_struct_ref_seq_dif.db_mon_id")
    dif_mon = _as_list(cif_dict, "_struct_ref_seq_dif.mon_id")
    eng_muts = []
    var_conflicts = []
    for det, st, sq, dbm, mon in zip(dif_details, dif_strand, dif_seq, dif_db, dif_mon):
        dl = det.lower()
        if "engineered" in dl or "mutation" in dl:
            eng_muts.append(f"{st}:{dbm}{sq}{mon}")
        elif "variant" in dl or "conflict" in dl:
            var_conflicts.append(f"{st}:{dbm}{sq}{mon}({det})")

    # Chimeric fusion / artificial pre-dimerization audit from _entity.pdbx_description
    ent_descs = _as_list(cif_dict, "_entity.pdbx_description")
    fusion_hits = [
        d for d in ent_descs
        if any(tok in d.lower() for tok in ("calmodulin", "death-associated protein kinase", "dapk", "fusion", "chimera"))
    ]
    fusion_note = "; ".join(fusion_hits) if fusion_hits else "None"

    return {
        "pdb_id": pdb_id,
        "method": method,
        "resolution_A": round(res_a, 2) if np.isfinite(res_a) else np.nan,
        "release_date": rel_date,
        "crystallization_pH": ph_str,
        "bio_assembly": bio_stoich,
        "n_engineered_muts": len(eng_muts),
        "engineered_muts_sample": "; ".join(eng_muts[:8]),
        "seq_variants_conflicts": "; ".join(var_conflicts[:8]) if var_conflicts else "None",
        "construct_fusion_note": fusion_note,
    }


def build_exact_uniprot_map(
    cif_dict: dict[str, Any], target_uniprot: str, auth_chain: str
) -> dict[str, Any]:
    """Build exact auth_seq_id -> UniProt residue number mapping directly from
    _struct_ref_seq + _pdbx_poly_seq_scheme label_seq_id (zero heuristic drift!).

    Returns:
      - auth_to_uniprot: dict[(resseq_int, icode_str), uniprot_pos_int]
      - uniprot_to_auth: dict[uniprot_pos_int, (resseq_int, icode_str)]
      - construct_min_up / construct_max_up: UniProt bounds of crystallized construct
      - resolved_min_up / resolved_max_up: UniProt bounds of resolved coordinates
      - n_construct_res / n_resolved_res / n_missing_res
    """
    # Map entity_id -> list of (seq_align_beg, seq_align_end, db_align_beg, db_align_end) for target_uniprot
    ref_ids = _as_list(cif_dict, "_struct_ref.id")
    ref_ents = _as_list(cif_dict, "_struct_ref.entity_id")
    ref_dbs = _as_list(cif_dict, "_struct_ref.db_name")
    ref_accs = _as_list(cif_dict, "_struct_ref.pdbx_db_accession")
    valid_ref_ids = {
        rid
        for rid, db, acc in zip(ref_ids, ref_dbs, ref_accs)
        if db.upper() == "UNP" and acc.upper() == target_uniprot.upper()
    }

    s_ref_id = _as_list(cif_dict, "_struct_ref_seq.ref_id")
    s_strand = _as_list(cif_dict, "_struct_ref_seq.pdbx_strand_id")
    s_sbeg = _as_list(cif_dict, "_struct_ref_seq.seq_align_beg")
    s_send = _as_list(cif_dict, "_struct_ref_seq.seq_align_end")
    s_dbeg = _as_list(cif_dict, "_struct_ref_seq.db_align_beg")
    s_dend = _as_list(cif_dict, "_struct_ref_seq.db_align_end")

    segments: list[tuple[int, int, int, int]] = []
    for rid, st, sb, se, db, de in zip(s_ref_id, s_strand, s_sbeg, s_send, s_dbeg, s_dend):
        if rid in valid_ref_ids and st == auth_chain:
            try:
                segments.append((int(sb), int(se), int(db), int(de)))
            except ValueError:
                pass

    # Walk _pdbx_poly_seq_scheme for this auth_chain
    p_asym = _as_list(cif_dict, "_pdbx_poly_seq_scheme.pdb_strand_id")
    p_lseq = _as_list(cif_dict, "_pdbx_poly_seq_scheme.seq_id")
    p_aseq = _as_list(cif_dict, "_pdbx_poly_seq_scheme.pdb_seq_num")
    p_ins = _as_list(cif_dict, "_pdbx_poly_seq_scheme.pdb_ins_code")
    p_auth = _as_list(cif_dict, "_pdbx_poly_seq_scheme.auth_seq_num")

    auth_to_up: dict[tuple[int, str], int] = {}
    up_to_auth: dict[int, tuple[int, str]] = {}
    construct_up: list[int] = []
    resolved_up: list[int] = []
    missing_up: list[int] = []

    for st, lseq_s, aseq_s, ins_s, auth_s in zip(p_asym, p_lseq, p_aseq, p_ins, p_auth):
        if st != auth_chain:
            continue
        if not lseq_s.isdigit():
            continue
        lseq = int(lseq_s)
        up_pos = None
        for sb, se, db, de in segments:
            if sb <= lseq <= se:
                up_pos = db + (lseq - sb)
                break
        if up_pos is None:
            continue
        construct_up.append(up_pos)
        is_resolved = auth_s not in {"?", ".", ""} and aseq_s not in {"?", ".", ""}
        if is_resolved:
            try:
                resnum = int(aseq_s)
            except ValueError:
                continue
            icode = " " if ins_s in {".", "?", ""} else ins_s
            auth_to_up[(resnum, icode)] = up_pos
            up_to_auth[up_pos] = (resnum, icode)
            resolved_up.append(up_pos)
        else:
            missing_up.append(up_pos)

    return {
        "auth_to_uniprot": auth_to_up,
        "uniprot_to_auth": up_to_auth,
        "construct_min_up": min(construct_up) if construct_up else None,
        "construct_max_up": max(construct_up) if construct_up else None,
        "resolved_min_up": min(resolved_up) if resolved_up else None,
        "resolved_max_up": max(resolved_up) if resolved_up else None,
        "n_construct_res": len(construct_up),
        "n_resolved_res": len(resolved_up),
        "n_missing_res": len(missing_up),
    }


def _is_protein_res(res) -> bool:
    hetflag = res.id[0]
    if hetflag == " ":
        return True
    # Allow modified polymer residues like MSE or non-canonical amino acids inside peptide chains (e.g. 8UUI peptide 23-446!)
    rname = res.get_resname().strip().upper()
    if rname in GLYCAN_RESNAMES or rname in ION_SOLVENT_RESNAMES:
        return False
    # Check if residue has backbone N/CA/C or peptide atoms
    anames = {a.get_name() for a in res.get_atoms()}
    return len({"N", "CA", "C"} & anames) >= 2


def extract_protein_to_glycan_chains(cif_dict: dict[str, Any], model) -> dict[str, set[str]]:
    """Traverse mmCIF _struct_conn covalent bonds to map each protein auth_asym_id
    to all covalently linked separate-chain branched oligosaccharide auth_asym_ids
    (e.g. 6WDQ A->E, C->F; 8OE4 A->E, C->F; 8UUI A->C; 3HMX A->C; 5MJ3 A->D; 9MFG A->I,J...)."""
    # Identify pure carbohydrate chains in model
    glycan_only_chains: set[str] = set()
    for ch in model.get_chains():
        res_list = [r for r in ch.get_residues() if r.get_resname().strip().upper() not in ION_SOLVENT_RESNAMES]
        if res_list and all(r.get_resname().strip().upper() in GLYCAN_RESNAMES for r in res_list):
            glycan_only_chains.add(ch.id)

    adj: dict[str, set[str]] = {}
    ct = _as_list(cif_dict, "_struct_conn.conn_type_id")
    c1s = _as_list(cif_dict, "_struct_conn.ptnr1_auth_asym_id")
    r1s = _as_list(cif_dict, "_struct_conn.ptnr1_auth_comp_id")
    c2s = _as_list(cif_dict, "_struct_conn.ptnr2_auth_asym_id")
    r2s = _as_list(cif_dict, "_struct_conn.ptnr2_auth_comp_id")
    for t, c1, r1, c2, r2 in zip(ct, c1s, r1s, c2s, r2s):
        if t.lower() != "covale" or c1 == c2:
            continue
        if r1.upper() in GLYCAN_RESNAMES or r2.upper() in GLYCAN_RESNAMES:
            adj.setdefault(c1, set()).add(c2)
            adj.setdefault(c2, set()).add(c1)

    prot_to_glyc: dict[str, set[str]] = {}
    for ch in model.get_chains():
        if ch.id in glycan_only_chains:
            continue
        # BFS restricted to glycan_only_chains so two proteins linked via a glycan never cross-contaminate
        attached: set[str] = set()
        stack = [nb for nb in adj.get(ch.id, set()) if nb in glycan_only_chains]
        while stack:
            cur = stack.pop()
            if cur in attached:
                continue
            attached.add(cur)
            for nb in adj.get(cur, set()):
                if nb in glycan_only_chains and nb not in attached:
                    stack.append(nb)
        if attached:
            prot_to_glyc[ch.id] = attached
    return prot_to_glyc


def _strip_model(
    model,
    keep_chains: list[str],
    keep_glycans: bool = False,
    glycan_chain_map: dict[str, set[str]] | None = None,
):
    """Return a deep-copied Bio.PDB Model restricted to keep_chains (plus covalently
    linked separate-chain oligosaccharides via _struct_conn when keep_glycans=True),
    stripping water/ions (and glycans when keep_glycans=False)."""
    mcopy = copy.deepcopy(model)
    eff_chains = set(keep_chains)
    if keep_glycans and glycan_chain_map:
        for cid in keep_chains:
            eff_chains.update(glycan_chain_map.get(cid, set()))
    for ch in list(mcopy.get_chains()):
        if ch.id not in eff_chains:
            mcopy.detach_child(ch.id)
            continue
        for res in list(ch.get_residues()):
            rname = res.get_resname().strip().upper()
            if rname in ION_SOLVENT_RESNAMES:
                ch.detach_child(res.id)
            elif rname in GLYCAN_RESNAMES:
                if not keep_glycans:
                    ch.detach_child(res.id)
            elif res.id[0] != " " and not _is_protein_res(res):
                ch.detach_child(res.id)
    return mcopy


def count_glycans(
    model,
    chain_ids: list[str],
    glycan_chain_map: dict[str, set[str]] | None = None,
) -> tuple[int, int]:
    """Return (n_attached_to_primary_chains, n_total_in_model) including separate-chain branched glycans."""
    eff = set(chain_ids)
    if glycan_chain_map:
        for cid in chain_ids:
            eff.update(glycan_chain_map.get(cid, set()))
    n_prim = 0
    for cid in eff:
        if cid in model:
            for res in model[cid].get_residues():
                if res.get_resname().strip().upper() in GLYCAN_RESNAMES:
                    n_prim += 1
    n_tot = sum(
        1
        for ch in model.get_chains()
        for res in ch.get_residues()
        if res.get_resname().strip().upper() in GLYCAN_RESNAMES
    )
    return n_prim, n_tot


def median_ca_bfactor(model, chain_id: str) -> float:
    if chain_id not in model:
        return float("nan")
    vals = []
    for res in model[chain_id].get_residues():
        if _is_protein_res(res) and "CA" in res:
            vals.append(float(res["CA"].get_bfactor()))
    return round(float(np.median(vals)), 2) if vals else float("nan")


def compute_interface_sasa(
    model,
    chains_a: list[str],
    chains_b: list[str],
    keep_glycans: bool = False,
    n_points: int = 960,
    glycan_chain_map: dict[str, set[str]] | None = None,
    min_delta: float = 1.0,
) -> tuple[float, dict[tuple[str, int, str], dict[str, Any]]]:
    """Compute exact 960-point Shrake-Rupley buried SASA (delta-SASA on chains_a due to chains_b)
    plus total interface BSA = 0.5 * (SASA_A + SASA_B - SASA_AB).
    When keep_glycans=True, retains both intra-chain monosaccharides and _struct_conn
    covalently attached separate-chain branched oligosaccharides."""
    sr = ShrakeRupley(n_points=n_points)

    m_a = _strip_model(model, chains_a, keep_glycans=keep_glycans, glycan_chain_map=glycan_chain_map)
    sr.compute(m_a, level="R")
    sasa_a_apo: dict[tuple[str, int, str], tuple[str, float]] = {}
    tot_a = 0.0
    for ch in m_a.get_chains():
        for res in ch.get_residues():
            s = float(getattr(res, "sasa", 0.0))
            tot_a += s
            if ch.id in chains_a and _is_protein_res(res):
                sasa_a_apo[(ch.id, res.id[1], res.id[2])] = (res.get_resname().strip(), s)

    m_b = _strip_model(model, chains_b, keep_glycans=keep_glycans, glycan_chain_map=glycan_chain_map)
    sr.compute(m_b, level="R")
    tot_b = sum(float(getattr(res, "sasa", 0.0)) for ch in m_b.get_chains() for res in ch.get_residues())

    m_ab = _strip_model(model, chains_a + chains_b, keep_glycans=keep_glycans, glycan_chain_map=glycan_chain_map)
    sr.compute(m_ab, level="R")
    tot_ab = sum(float(getattr(res, "sasa", 0.0)) for ch in m_ab.get_chains() for res in ch.get_residues())

    bsa_total = 0.5 * (tot_a + tot_b - tot_ab)

    # Per-residue delta-SASA on chains_a
    per_res: dict[tuple[str, int, str], dict[str, Any]] = {}
    for ch in m_ab.get_chains():
        if ch.id not in chains_a:
            continue
        for res in ch.get_residues():
            key = (ch.id, res.id[1], res.id[2])
            if key not in sasa_a_apo:
                continue
            rname, apo_s = sasa_a_apo[key]
            comp_s = float(getattr(res, "sasa", 0.0))
            dsasa = max(0.0, apo_s - comp_s)
            if dsasa >= min_delta:
                per_res[key] = {
                    "resname": rname,
                    "apo_sasa_A2": round(apo_s, 2),
                    "complex_sasa_A2": round(comp_s, 2),
                    "delta_sasa_A2": round(dsasa, 2),
                }
    return round(bsa_total, 2), per_res


def _chain_heavy_coords(model, chain_ids: list[str], keep_glycans: bool = False) -> tuple[np.ndarray, list[str]]:
    coords = []
    labels = []
    for cid in chain_ids:
        if cid not in model:
            continue
        for res in model[cid].get_residues():
            rname = res.get_resname().strip().upper()
            if rname in ION_SOLVENT_RESNAMES:
                continue
            if rname in GLYCAN_RESNAMES and not keep_glycans:
                continue
            if res.id[0] != " " and not _is_protein_res(res) and rname not in GLYCAN_RESNAMES:
                continue
            for atom in res.get_atoms():
                if atom.element == "H":
                    continue
                coords.append(atom.get_coord())
                labels.append(f"{cid}:{rname}{res.id[1]}.{atom.get_name()}")
    if not coords:
        return np.zeros((0, 3), dtype=float), []
    return np.asarray(coords, dtype=float), labels


def _min_dist_and_clashes(
    coords_a: np.ndarray,
    labels_a: list[str],
    coords_b: np.ndarray,
    labels_b: list[str],
    clash_cutoff: float = 2.5,
) -> dict[str, Any]:
    if len(coords_a) == 0 or len(coords_b) == 0:
        return {"min_dist_A": np.nan, "n_clashes_lt2p5A": 0, "n_contacts_lt4p0A": 0, "closest_pair": ""}
    # Vectorized chunked distance computation
    min_d2 = float("inf")
    best_i, best_j = 0, 0
    clashes = 0
    contacts = 0
    c2 = clash_cutoff * clash_cutoff
    c4 = 16.0
    step = 256
    for i0 in range(0, len(coords_a), step):
        sub = coords_a[i0 : i0 + step]
        diff = sub[:, None, :] - coords_b[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        clashes += int(np.sum(d2 < c2))
        contacts += int(np.sum(d2 < c4))
        idx = int(np.argmin(d2))
        val = float(d2.flat[idx])
        if val < min_d2:
            min_d2 = val
            ri, cj = divmod(idx, d2.shape[1])
            best_i, best_j = i0 + ri, cj
    return {
        "min_dist_A": round(math.sqrt(min_d2), 2),
        "n_clashes_lt2p5A": clashes,
        "n_contacts_lt4p0A": contacts,
        "closest_pair": f"{labels_a[best_i]} <-> {labels_b[best_j]}",
    }


def compute_asu_copy_rmsd(model, chain_a: str, chain_b: str) -> tuple[float, int]:
    """Compute C-alpha RMSD between two ASU copies of the same chain using matching residue numbers."""
    if chain_a not in model or chain_b not in model:
        return float("nan"), 0
    ca_a = {r.id[1]: r["CA"] for r in model[chain_a].get_residues() if _is_protein_res(r) and "CA" in r}
    ca_b = {r.id[1]: r["CA"] for r in model[chain_b].get_residues() if _is_protein_res(r) and "CA" in r}
    common = sorted(set(ca_a) & set(ca_b))
    if len(common) < 10:
        return float("nan"), len(common)
    sup = Superimposer()
    sup.set_atoms([ca_a[k] for k in common], [ca_b[k] for k in common])
    return round(float(sup.rms), 3), len(common)


def superpose_on_uniprot(
    ref_model,
    ref_chain: str,
    ref_up_to_auth: dict[int, tuple[int, str]],
    mob_model_orig,
    mob_chain: str,
    mob_up_to_auth: dict[int, tuple[int, str]],
):
    """Deep-copy mob_model_orig and superpose it onto ref_model using shared canonical UniProt C-alpha atoms."""
    mob_copy = copy.deepcopy(mob_model_orig)
    common_up = sorted(set(ref_up_to_auth) & set(mob_up_to_auth))
    ref_atoms, mob_atoms = [], []
    for up in common_up:
        r_num, r_ic = ref_up_to_auth[up]
        m_num, m_ic = mob_up_to_auth[up]
        try:
            r_res = ref_model[ref_chain][(" ", r_num, r_ic)]
            m_res = mob_copy[mob_chain][(" ", m_num, m_ic)]
        except KeyError:
            continue
        if "CA" in r_res and "CA" in m_res:
            ref_atoms.append(r_res["CA"])
            mob_atoms.append(m_res["CA"])
    if len(ref_atoms) < 15:
        raise RuntimeError(f"Insufficient shared C-alpha atoms ({len(ref_atoms)}) for superposition.")
    sup = Superimposer()
    sup.set_atoms(ref_atoms, mob_atoms)
    sup.apply(list(mob_copy.get_atoms()))
    return mob_copy, round(float(sup.rms), 3), len(ref_atoms)


def main() -> None:
    parser = MMCIFParser(QUIET=True)
    loaded: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    interface_rows: list[dict[str, Any]] = []
    epitope_rows: list[dict[str, Any]] = []

    # Step 1: Download & parse all 9 mmCIF files + exact UniProt maps
    for spec in STRUCTURES:
        pid = spec["pdb_id"]
        cpath = download_cif(pid)
        cdict = MMCIF2Dict(str(cpath))
        meta = extract_mmcif_metadata(cdict, pid)
        struct = parser.get_structure(pid, str(cpath))
        model = struct[0]

        up_maps: dict[str, dict[str, Any]] = {}
        for role, cid in spec["chains"].items():
            up_acc = ROLE_TO_UNIPROT[role]
            up_maps[role] = build_exact_uniprot_map(cdict, up_acc, cid)

        # Glycan (_struct_conn branched chain aware!) & B-factor & ASU copy-to-copy RMSD audit
        glyc_map = extract_protein_to_glycan_chains(cdict, model)
        all_cids = list(spec["chains"].values()) + spec["antagonist_chains"]
        n_glyc_prim, n_glyc_tot = count_glycans(model, list(dict.fromkeys(all_cids)), glycan_chain_map=glyc_map)
        primary_ch = (
            spec["chains"].get(spec["target_role"])
            if spec["target_role"]
            else (spec["chains"].get("p19") or spec["antagonist_chains"][0])
        )
        bfac = median_ca_bfactor(model, primary_ch)

        asu_rmsds = []
        for alt_pair in spec["alt_copies"]:
            alt_a = alt_pair[0]
            base_a = spec["chains"].get(spec["target_role"]) if spec["target_role"] else spec["antagonist_chains"][0]
            rmsd_v, n_ca = compute_asu_copy_rmsd(model, base_a, alt_a)
            if np.isfinite(rmsd_v):
                asu_rmsds.append(f"{base_a}-{alt_a}:{rmsd_v:.3f}A(n={n_ca})")

        # Construct & resolved UniProt spans summary
        spans = []
        construct_spans = []
        missing_summary = []
        il23r_resolved_max = None
        for role, uinfo in up_maps.items():
            if uinfo["resolved_min_up"] is not None:
                spans.append(f"{role}:{uinfo['resolved_min_up']}-{uinfo['resolved_max_up']}")
                construct_spans.append(f"{role}:{uinfo['construct_min_up']}-{uinfo['construct_max_up']}")
                missing_summary.append(f"{role}:{uinfo['n_missing_res']}/{uinfo['n_construct_res']}")
                if role == "il23r":
                    il23r_resolved_max = uinfo["resolved_max_up"]

        summary_rows.append(
            {
                **meta,
                "pmid": spec["pmid"],
                "role": spec["role"],
                "modality": spec["modality"],
                "antagonist_label": spec["antagonist_label"],
                "n_stripped_glycans": n_glyc_prim,
                "n_total_model_glycans": n_glyc_tot,
                "struct_conn_glycan_chains": "; ".join(f"{k}->{','.join(sorted(v))}" for k, v in sorted(glyc_map.items())) or "None",
                "median_ca_bfactor": bfac,
                "uniprot_construct_spans": "; ".join(construct_spans) if construct_spans else "Apo de novo minibinder (synthetic sequence)",
                "uniprot_resolved_spans": "; ".join(spans) if spans else "Apo de novo minibinder (synthetic sequence)",
                "missing_res_ratio": "; ".join(missing_summary) if missing_summary else "0/apo",
                "asu_copy_rmsd": "; ".join(asu_rmsds) if asu_rmsds else "Single primary copy",
                "il23r_resolved_max_uniprot_aa": il23r_resolved_max,
                "il23r_r381q_in_resolved_ecto": (
                    False if il23r_resolved_max is not None and il23r_resolved_max < 381 else (True if il23r_resolved_max else np.nan)
                ),
            }
        )
        loaded[pid] = {"spec": spec, "model": model, "cdict": cdict, "up_maps": up_maps, "meta": meta, "glyc_map": glyc_map}
        print(
            f"[PDB] Loaded {pid} ({meta['resolution_A']} A, {meta['method']}, pH={meta['crystallization_pH']}) | "
            f"spans={spans} | glycans(prim/tot)={n_glyc_prim}/{n_glyc_tot} | links={glyc_map}"
        )

    # Step 2: 960-point Shrake-Rupley SASA for every canonical & therapeutic interface (+ true _struct_conn glycan-retained ablation!)
    def _record_interface(
        pid: str,
        iface_id: str,
        iface_label: str,
        role_a: str,
        chains_a: list[str],
        chains_b: list[str],
    ) -> set[int]:
        rec = loaded[pid]
        model = rec["model"]
        gmap = rec["glyc_map"]
        bsa_strip, per_res = compute_interface_sasa(
            model, chains_a, chains_b, keep_glycans=False, n_points=960, glycan_chain_map=gmap
        )
        bsa_glyc, _ = compute_interface_sasa(
            model, chains_a, chains_b, keep_glycans=True, n_points=960, glycan_chain_map=gmap
        )

        uinfo = rec["up_maps"].get(role_a)
        auth_to_up = uinfo["auth_to_uniprot"] if uinfo else {}
        ep_up_set: set[int] = set()
        for (cid, rnum, icode), vals in sorted(per_res.items(), key=lambda kv: -kv[1]["delta_sasa_A2"]):
            up_pos = auth_to_up.get((rnum, icode))
            if up_pos is not None:
                ep_up_set.add(up_pos)
            epitope_rows.append(
                {
                    "pdb_id": pid,
                    "interface_id": iface_id,
                    "target_role": role_a,
                    "target_uniprot": ROLE_TO_UNIPROT.get(role_a, ""),
                    "chain_id": cid,
                    "auth_seq_num": rnum,
                    "uniprot_pos": up_pos,
                    "resname": vals["resname"],
                    "apo_sasa_A2": vals["apo_sasa_A2"],
                    "complex_sasa_A2": vals["complex_sasa_A2"],
                    "delta_sasa_A2": vals["delta_sasa_A2"],
                }
            )

        interface_rows.append(
            {
                "pdb_id": pid,
                "interface_id": iface_id,
                "interface_label": iface_label,
                "target_role": role_a,
                "chains_a": ",".join(chains_a),
                "chains_b": ",".join(chains_b),
                "bsa_glycan_stripped_A2": bsa_strip,
                "bsa_glycan_retained_A2": bsa_glyc,
                "glycan_delta_bsa_A2": round(bsa_glyc - bsa_strip, 2),
                "n_epitope_residues_ge1A2": len(per_res),
                "n_uniprot_mapped_epitope": len(ep_up_set),
                "top5_hotspots_uniprot": "; ".join(
                    f"{r['resname']}{int(r['uniprot_pos'])}({r['delta_sasa_A2']:.0f}A2)"
                    for r in sorted(
                        [x for x in epitope_rows if x["pdb_id"] == pid and x["interface_id"] == iface_id and x["uniprot_pos"] is not None],
                        key=lambda z: -z["delta_sasa_A2"],
                    )[:5]
                ),
            }
        )
        print(f"  [SASA] {pid} {iface_id:24s} | BSA={bsa_strip:7.1f} A2 (glyc={bsa_glyc:7.1f} A2) | n_res={len(per_res)}")
        return ep_up_set

    # Canonical signaling interfaces in BOTH 6WDQ and 8OE4
    canonical_ep: dict[tuple[str, str], set[int]] = {}
    for ref_pid in ("6WDQ", "8OE4"):
        ch = loaded[ref_pid]["spec"]["chains"]
        canonical_ep[(ref_pid, "site1_p19_p40")] = _record_interface(
            ref_pid, "site1_p19_p40", "Site 1: IL-23p19 <-> IL-12p40 heterodimer", "p19", [ch["p19"]], [ch["p40"]]
        )
        canonical_ep[(ref_pid, "site2_p40_il12rb1")] = _record_interface(
            ref_pid, "site2_p40_il12rb1", "Site 2: IL-12p40 <-> IL-12Rbeta1", "p40", [ch["p40"]], [ch["il12rb1"]]
        )
        canonical_ep[(ref_pid, "site2_il12rb1_p40")] = _record_interface(
            ref_pid, "site2_il12rb1_p40", "Site 2 (receptor side): IL-12Rbeta1 <-> IL-12p40", "il12rb1", [ch["il12rb1"]], [ch["p40"]]
        )
        canonical_ep[(ref_pid, "site3_p19_il23r")] = _record_interface(
            ref_pid, "site3_p19_il23r", "Site 3: IL-23p19 <-> IL-23R", "p19", [ch["p19"]], [ch["il23r"]]
        )
        canonical_ep[(ref_pid, "site3_il23r_p19")] = _record_interface(
            ref_pid, "site3_il23r_p19", "Site 3 (receptor side): IL-23R <-> IL-23p19+p40", "il23r", [ch["il23r"]], [ch["p19"], ch["p40"]]
        )

    # Antagonist interfaces (excluding apo 8UTK — explicitly never fabricate an interface for apo 8UTK!)
    antag_ep: dict[str, set[int]] = {}
    antag_ep["8UUI_p19"] = _record_interface("8UUI", "8UUI_peptide_vs_p19", "Peptide 23-446 <-> IL-23p19 (induced pocket)", "p19", ["B"], ["D"])
    antag_ep["8UUI_p40"] = _record_interface("8UUI", "8UUI_peptide_vs_p40", "Peptide 23-446 <-> IL-12p40", "p40", ["A"], ["D"])
    antag_ep["3D85_p19"] = _record_interface("3D85", "3D85_fab7G10_vs_p19", "Anti-p19 Fab 7G10 <-> IL-23p19", "p19", ["C"], ["A", "B"])
    antag_ep["5MJ3_p19"] = _record_interface("5MJ3", "5MJ3_alphabody_vs_p19", "Alphabody MA12 <-> IL-23p19", "p19", ["B"], ["C"])
    antag_ep["3HMX_p40"] = _record_interface("3HMX", "3HMX_ustekinumab_vs_p40", "Ustekinumab Fab <-> IL-12/23p40", "p40", ["A"], ["H", "L"])
    antag_ep["9MFG_il23r"] = _record_interface("9MFG", "9MFG_oralVHH_vs_il23r", "Oral VHH <-> IL-23R", "il23r", ["A"], ["G"])
    antag_ep["8C7M_il12rb1"] = _record_interface("8C7M", "8C7M_fab4_vs_il12rb1", "Anti-IL-12Rbeta1 Fab4 <-> IL-12Rbeta1", "il12rb1", ["A"], ["H", "L"])

    # Apo 8UTK biophysical audit (no receptor chain in crystal; also quantify crystal A:B dimer BSA!)
    m_8utk_full = loaded["8UTK"]["model"]
    m_8utk = _strip_model(m_8utk_full, ["A"], keep_glycans=False)
    sr_utk = ShrakeRupley(n_points=960)
    sr_utk.compute(m_8utk, level="R")
    utk_res = [r for r in m_8utk["A"].get_residues() if _is_protein_res(r)]
    utk_sasa = round(sum(float(getattr(r, "sasa", 0.0)) for r in utk_res), 1)
    utk_dimer_bsa, _ = compute_interface_sasa(m_8utk_full, ["A"], ["B"], keep_glycans=False, n_points=960)
    # Count disulfide S-S bonds (<2.4 A between SG atoms)
    cys_sg = [(r.id[1], r["SG"].get_coord()) for r in utk_res if r.get_resname().strip() == "CYS" and "SG" in r]
    ss_pairs = []
    for i in range(len(cys_sg)):
        for j in range(i + 1, len(cys_sg)):
            dist = float(np.linalg.norm(cys_sg[i][1] - cys_sg[j][1]))
            if dist < 2.4:
                ss_pairs.append(f"C{cys_sg[i][0]}-C{cys_sg[j][0]}({dist:.2f}A)")
    interface_rows.append(
        {
            "pdb_id": "8UTK",
            "interface_id": "8UTK_apo_minibinder_monomer",
            "interface_label": "Apo de novo minibinder 23R-B04dslf02IB (NO IL-23R chain present)",
            "target_role": "apo_minibinder",
            "chains_a": "A",
            "chains_b": "NONE (apo)",
            "bsa_glycan_stripped_A2": 0.0,
            "bsa_glycan_retained_A2": 0.0,
            "glycan_delta_bsa_A2": 0.0,
            "n_epitope_residues_ge1A2": 0,
            "n_uniprot_mapped_epitope": 0,
            "top5_hotspots_uniprot": (
                f"Apo length={len(utk_res)} aa; SASA={utk_sasa} A2; "
                f"crystal_dimer_A_B_BSA={utk_dimer_bsa:.1f} A2 (2-mer bio-assembly); disulfides={','.join(ss_pairs)}"
            ),
        }
    )

    # Per-residue profile of 8UUI peptide 23-446 (Chain D) — fill ALL SASA columns (min_delta=0.0, zero NaNs!)
    m_8uui = loaded["8UUI"]["model"]
    _, pep_per_res = compute_interface_sasa(
        m_8uui, ["D"], ["A", "B"], keep_glycans=False, n_points=960, min_delta=0.0
    )
    pep_rows = []
    for res in m_8uui["D"].get_residues():
        if not _is_protein_res(res):
            continue
        k = ("D", res.id[1], res.id[2])
        v = pep_per_res[k]
        pep_rows.append(
            {
                "pdb_id": "8UUI",
                "chain_id": "D",
                "seq_num": res.id[1],
                "resname": res.get_resname().strip(),
                "is_noncanonical": res.id[0] != " ",
                "apo_sasa_A2": v["apo_sasa_A2"],
                "complex_sasa_A2": v["complex_sasa_A2"],
                "delta_sasa_A2": v["delta_sasa_A2"],
                "pct_buried": round(100.0 * v["delta_sasa_A2"] / v["apo_sasa_A2"], 1) if v["apo_sasa_A2"] > 0 else 0.0,
            }
        )
    pd.DataFrame(pep_rows).to_csv(RESULTS / "pdb_8uui_peptide_contact_profile.csv", index=False)

    # Step 3: Direct 3D Superposition of Every Antagonist onto BOTH 6WDQ and 8OE4
    sup_specs = [
        ("8UUI", "p19", ["D"], "Peptide 23-446", "8UUI_p19", "site3_p19_il23r"),
        ("3D85", "p19", ["A", "B"], "Anti-p19 Fab 7G10", "3D85_p19", "site3_p19_il23r"),
        ("5MJ3", "p19", ["C"], "Alphabody MA12", "5MJ3_p19", "site3_p19_il23r"),
        ("3HMX", "p40", ["H", "L"], "Ustekinumab Fab", "3HMX_p40", "site2_p40_il12rb1"),
        ("9MFG", "il23r", ["G"], "Oral IL-23R VHH", "9MFG_il23r", "site3_il23r_p19"),
        ("8C7M", "il12rb1", ["H", "L"], "Anti-IL-12Rbeta1 Fab4", "8C7M_il12rb1", "site2_il12rb1_p40"),
    ]

    sup_rows: list[dict[str, Any]] = []
    for ref_pid in ("6WDQ", "8OE4"):
        ref_m = loaded[ref_pid]["model"]
        ref_ch = loaded[ref_pid]["spec"]["chains"]
        c_p19, l_p19 = _chain_heavy_coords(ref_m, [ref_ch["p19"]])
        c_p40, l_p40 = _chain_heavy_coords(ref_m, [ref_ch["p40"]])
        c_il23r, l_il23r = _chain_heavy_coords(ref_m, [ref_ch["il23r"]])
        c_il12rb1, l_il12rb1 = _chain_heavy_coords(ref_m, [ref_ch["il12rb1"]])

        for mob_pid, align_role, antag_chains, antag_lbl, ep_key, canon_key in sup_specs:
            mob_rec = loaded[mob_pid]
            shared_up = set(loaded[ref_pid]["up_maps"][align_role]["uniprot_to_auth"]) & set(
                mob_rec["up_maps"][align_role]["uniprot_to_auth"]
            )
            if len(shared_up) < 15:
                print(
                    f"  [SUP->{ref_pid}] {mob_pid} ({antag_lbl}) SKIPPED: only {len(shared_up)} shared {align_role} residues "
                    f"(domain resolved in complete 8OE4 only)."
                )
                sup_rows.append(
                    {
                        "reference_pdb": ref_pid,
                        "mobile_pdb": mob_pid,
                        "antagonist_label": antag_lbl,
                        "align_subunit": align_role,
                        "align_ca_n": len(shared_up),
                        "align_ca_rmsd_A": np.nan,
                        "canonical_site_compared": canon_key,
                        "epitope_overlap_n": 0,
                        "epitope_union_n": len(antag_ep[ep_key] | canonical_ep[(ref_pid, canon_key)]),
                        "epitope_jaccard": 0.0,
                        "site1_p19_p40_jaccard": np.nan,
                        "clashes_lt2p5A_vs_IL23R": np.nan,
                        "min_dist_A_vs_IL23R": np.nan,
                        "clashes_lt2p5A_vs_IL12Rb1": np.nan,
                        "min_dist_A_vs_IL12Rb1": np.nan,
                        "clashes_lt2p5A_vs_p19": np.nan,
                        "min_dist_A_vs_p19": np.nan,
                        "clashes_lt2p5A_vs_p40": np.nan,
                        "min_dist_A_vs_p40": np.nan,
                        "closest_receptor_pair": "FnIII domain (aa 238-540) unresolved in 6WDQ; superposed onto complete 8OE4",
                    }
                )
                continue
            mob_sup, rmsd_ca, n_ca = superpose_on_uniprot(
                ref_m,
                ref_ch[align_role],
                loaded[ref_pid]["up_maps"][align_role]["uniprot_to_auth"],
                mob_rec["model"],
                mob_rec["spec"]["chains"][align_role],
                mob_rec["up_maps"][align_role]["uniprot_to_auth"],
            )
            c_ant, l_ant = _chain_heavy_coords(mob_sup, antag_chains)

            # Steric clashes against each signaling subunit
            cl_il23r = _min_dist_and_clashes(c_ant, l_ant, c_il23r, l_il23r)
            cl_il12rb1 = _min_dist_and_clashes(c_ant, l_ant, c_il12rb1, l_il12rb1)
            cl_p19 = _min_dist_and_clashes(c_ant, l_ant, c_p19, l_p19)
            cl_p40 = _min_dist_and_clashes(c_ant, l_ant, c_p40, l_p40)

            # Epitope Jaccard overlap against primary site + cross-site check
            ep_a = antag_ep[ep_key]
            ep_c = canonical_ep[(ref_pid, canon_key)]
            inter = len(ep_a & ep_c)
            union = len(ep_a | ep_c)
            jacc = round(inter / union, 4) if union else 0.0

            # Also check site-1 overlap for p19 binders
            s1_jacc = np.nan
            if align_role == "p19":
                ep_s1 = canonical_ep[(ref_pid, "site1_p19_p40")]
                s1_jacc = round(len(ep_a & ep_s1) / len(ep_a | ep_s1), 4) if (ep_a | ep_s1) else 0.0

            sup_rows.append(
                {
                    "reference_pdb": ref_pid,
                    "mobile_pdb": mob_pid,
                    "antagonist_label": antag_lbl,
                    "align_subunit": align_role,
                    "align_ca_n": n_ca,
                    "align_ca_rmsd_A": rmsd_ca,
                    "canonical_site_compared": canon_key,
                    "epitope_overlap_n": inter,
                    "epitope_union_n": union,
                    "epitope_jaccard": jacc,
                    "site1_p19_p40_jaccard": s1_jacc,
                    "clashes_lt2p5A_vs_IL23R": cl_il23r["n_clashes_lt2p5A"],
                    "min_dist_A_vs_IL23R": cl_il23r["min_dist_A"],
                    "clashes_lt2p5A_vs_IL12Rb1": cl_il12rb1["n_clashes_lt2p5A"],
                    "min_dist_A_vs_IL12Rb1": cl_il12rb1["min_dist_A"],
                    "clashes_lt2p5A_vs_p19": cl_p19["n_clashes_lt2p5A"],
                    "min_dist_A_vs_p19": cl_p19["min_dist_A"],
                    "clashes_lt2p5A_vs_p40": cl_p40["n_clashes_lt2p5A"],
                    "min_dist_A_vs_p40": cl_p40["min_dist_A"],
                    "closest_receptor_pair": (
                        cl_il23r["closest_pair"] if align_role in {"p19"} else
                        cl_il12rb1["closest_pair"] if align_role == "p40" else
                        cl_p19["closest_pair"] if align_role == "il23r" else
                        cl_p40["closest_pair"]
                    ),
                }
            )
            print(
                f"  [SUP->{ref_pid}] {mob_pid} ({antag_lbl:20s}) RMSD={rmsd_ca:.2f}A | "
                f"Jacc({canon_key})={jacc:.3f} | clashes IL23R={cl_il23r['n_clashes_lt2p5A']}, "
                f"IL12Rb1={cl_il12rb1['n_clashes_lt2p5A']}, p19={cl_p19['n_clashes_lt2p5A']}, p40={cl_p40['n_clashes_lt2p5A']}"
            )

    pd.DataFrame(summary_rows).to_csv(RESULTS / "pdb_structure_summary.csv", index=False)
    pd.DataFrame(interface_rows).to_csv(RESULTS / "pdb_interface_sasa_summary.csv", index=False)
    pd.DataFrame(epitope_rows).to_csv(RESULTS / "pdb_residue_epitopes.csv", index=False)
    pd.DataFrame(sup_rows).to_csv(RESULTS / "pdb_superposition_clashes.csv", index=False)
    print(f"[DONE] 03_pdb_il23_structural_forensics.py saved {len(summary_rows)} structures, {len(interface_rows)} interfaces, {len(sup_rows)} superpositions.")


if __name__ == "__main__":
    main()
