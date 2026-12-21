"""Build unified 93 bp (45 upstream + ATG + 45 downstream) 13-dim transcript annotations.

Generates:
  1. clinvar_static/annotations_93.csv + clinvar_static/annotation_manifest.json (159 rows)
  2. annotations13/annotations_93.csv + annotations13/PREPARATION.json (4,383 rows)

For ClinVar159, all 13 columns are computed directly from the 93 bp spliced transcript
window (upstream 45 nt + ATG 3 nt + downstream 45 nt) and verified to have 0 diffs on the
12 non-r_original_kozak columns against the frozen annotations_48.csv.

For Modeling 4,383, the 12 frozen columns from annotations_48.csv are preserved verbatim
to avoid unintended drift, while r_original_kozak is populated strictly for usable rows
(b_log_affected != '') as the median kozak(seq_alt, 45) across valid start_lost transcripts.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PKG = Path(__file__).resolve().parents[1]
from features.reference_utils.gencode_transcripts import Fasta, kozak, reverse_complement  # noqa: E402

COLUMNS = (
    "b_log_affected",
    "b_fraction",
    "b_log_unaffected_starts",
    "b_mane",
    "r_original_kozak",
    "r_candidate_fraction",
    "r_first_distance_log",
    "r_strong_candidate_fraction",
    "r_first_candidate_kozak",
    "r_early_candidate_count_log",
    "mane_window_has_atg",
    "mane_window_first_distance_log",
    "mane_window_first_distance_fraction",
)
UPSTREAM_NT = 45
CODING_WIDTH = 48
TOTAL_WIDTH = UPSTREAM_NT + CODING_WIDTH  # 93
R_FIELDS = (
    "r_original_kozak",
    "r_candidate_fraction",
    "r_first_distance_log",
    "r_strong_candidate_fraction",
    "r_first_candidate_kozak",
    "r_early_candidate_count_log",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(value: str) -> str:
    return re.sub(r"\.\d+(?=_PAR_Y$|$)", "", value or "")


def normalize_key(value: str) -> str:
    parts = value.replace("chr", "", 1).split(":")
    require(len(parts) == 4, f"invalid VEP variant key: {value}")
    return ":".join(parts)


def variant_key(row: Dict[str, str]) -> str:
    return ":".join(str(row[name]) for name in ("Chrom", "Pos", "Ref", "Alt"))


def read_vep_files(paths: List[Path], rows: List[Dict[str, str]]) -> Tuple[Dict[str, List[Dict[str, str]]], Dict[str, List[Dict[str, str]]]]:
    targets = {variant_key(row) for row in rows}
    all_pc: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    start_hits: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    covered = set()
    seen = set()
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            data = (line for line in handle if not line.startswith("##"))
            reader = csv.DictReader(data, delimiter="\t")
            required = {"#Uploaded_variation", "Feature", "Consequence", "BIOTYPE"}
            require(required <= set(reader.fieldnames or ()), f"VEP header lacks required columns in {path}")
            for hit in reader:
                raw_key = hit.get("variant_key") or hit.get("#Uploaded_variation") or ""
                if not raw_key:
                    continue
                key = normalize_key(raw_key)
                if key not in targets:
                    continue
                covered.add(key)
                if hit.get("BIOTYPE") != "protein_coding":
                    continue
                signature = (
                    key,
                    hit.get("Feature", ""),
                    hit.get("Consequence", ""),
                    hit.get("Codons", ""),
                    hit.get("STRAND", ""),
                )
                if signature in seen:
                    continue
                seen.add(signature)
                hit = dict(hit)
                hit["_variant_key"] = key
                all_pc[key].append(hit)
                if hit.get("Feature_type") == "Transcript" and "start_lost" in hit.get("Consequence", "").split(","):
                    start_hits[key].append(hit)
    require(covered == targets, f"VEP does not cover all targets: missing {len(targets - covered)}")
    return all_pc, start_hits


def parse_gtf_single_pass(gtf_path: Path, wanted_tx: set, wanted_genes: set):
    models: Dict[str, Dict[str, Any]] = {}
    by_stable: Dict[str, List[str]] = defaultdict(list)
    catalog: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]] = defaultdict(dict)
    tid_re = re.compile(r'transcript_id "([^"]+)"')
    gid_re = re.compile(r'gene_id "([^"]+)"')
    tag_re = re.compile(r'tag "([^"]+)"')

    with gzip.open(gtf_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line or line[0] == "#":
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                continue
            ftype = fields[2]
            if ftype not in ("transcript", "exon", "CDS", "start_codon", "stop_codon"):
                continue
            attr = fields[8]
            gm = gid_re.search(attr)
            if not gm:
                continue
            g_stable = stable_id(gm.group(1))
            in_gene = g_stable in wanted_genes
            tm = tid_re.search(attr)
            if not tm:
                continue
            tid = tm.group(1)
            t_stable = tid.split(".")[0]
            in_tx = t_stable in wanted_tx
            if not in_gene and not in_tx:
                continue
            start_pos, end_pos = int(fields[3]), int(fields[4])
            if in_tx:
                tx = models.get(tid)
                if tx is None:
                    tx = {
                        "chrom": fields[0],
                        "strand": fields[6],
                        "gene_id": gm.group(1),
                        "tags": set(),
                        "exon": [],
                        "CDS": [],
                        "start_codon": [],
                        "stop_codon": [],
                        "recoding": False,
                    }
                    models[tid] = tx
                    by_stable[t_stable].append(tid)
                for tag in tag_re.findall(attr):
                    tx["tags"].add(tag)
                if "transl_except" in attr or "exception" in attr:
                    tx["recoding"] = True
                if ftype != "transcript":
                    tx[ftype].append((start_pos, end_pos, fields[7]))
            if in_gene and 'transcript_type "protein_coding"' in attr:
                key = (tid, fields[0], fields[6])
                cm = catalog[g_stable].get(key)
                if cm is None:
                    cm = {
                        "id": tid,
                        "gene": g_stable,
                        "chrom": fields[0].replace("chr", "", 1),
                        "strand": fields[6],
                        "starts": set(),
                        "cds": [],
                        "nf": False,
                    }
                    catalog[g_stable][key] = cm
                if "cds_start_NF" in attr:
                    cm["nf"] = True
                if ftype == "start_codon":
                    cm["starts"].update(range(start_pos, end_pos + 1))
                elif ftype == "CDS":
                    cm["cds"].append((start_pos, end_pos))
    return models, by_stable, catalog


def fetch_coords(fasta: Fasta, chrom: str, coords: List[Optional[int]]) -> str:
    out = ["N"] * len(coords)
    i = 0
    n = len(coords)
    while i < n:
        p = coords[i]
        if p is None:
            i += 1
            continue
        j = i + 1
        step = 0
        if j < n and coords[j] is not None and abs(coords[j] - p) == 1:
            step = coords[j] - p
            while j < n and coords[j] is not None and coords[j] == coords[j - 1] + step:
                j += 1
        lo = min(coords[i], coords[j - 1])
        hi = max(coords[i], coords[j - 1])
        seq = fasta.fetch(chrom, lo, hi)
        if step == -1:
            seq = seq[::-1]
        for k, ch in enumerate(seq):
            out[i + k] = ch
        i = j
    return "".join(out)


def valid_catalog_transcript(model: Dict[str, Any]) -> bool:
    return (
        not model["nf"]
        and len(model["starts"]) == 3
        and all(any(start <= pos <= end for start, end in model["cds"]) for pos in model["starts"])
    )


def catalog_values(
    row: Dict[str, str],
    all_pc: List[Dict[str, str]],
    start_hits: List[Dict[str, str]],
    catalog: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]],
) -> Dict[str, Any]:
    genes = {stable_id(hit.get("Gene", "")) for hit in all_pc if hit.get("Gene") not in ("", "-", ".")}
    values: Dict[str, Any] = {column: None for column in COLUMNS}
    if not start_hits:
        values["status"] = "no_pc_startlost"
        return values
    if any(gene not in catalog for gene in genes):
        values["status"] = "gene_unmapped"
        return values
    transcripts = [model for gene in genes for model in catalog[gene].values()]
    valid = [model for model in transcripts if valid_catalog_transcript(model)]
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for model in transcripts:
        by_id[stable_id(model["id"])].append(model)
    bad = []
    chrom = str(row["Chrom"]).replace("chr", "", 1)
    position = int(row["Pos"])
    for hit in start_hits:
        matches = by_id.get(stable_id(hit.get("Feature", "")), [])
        if len(matches) != 1:
            bad.append("mapping")
            continue
        model = matches[0]
        if (
            model["chrom"] != chrom
            or model["strand"] != ("+" if hit.get("STRAND") == "1" else "-")
            or stable_id(model["gene"]) != stable_id(hit.get("Gene", ""))
            or not valid_catalog_transcript(model)
            or position not in model["starts"]
        ):
            bad.append("mapping")
        codons = hit.get("Codons", "").upper().split("/")
        if (
            len(codons) != 2
            or any(len(codon) != 3 for codon in codons)
            or codons[0] != "ATG"
            or any(base not in "ACGT" for codon in codons for base in codon)
        ):
            bad.append("codon")
        elif valid_catalog_transcript(model) and position in model["starts"]:
            ordered = sorted(model["starts"], reverse=model["strand"] == "-")
            idx = ordered.index(position)
            ref = row["Ref"] if model["strand"] == "+" else reverse_complement(row["Ref"])
            alt = row["Alt"] if model["strand"] == "+" else reverse_complement(row["Alt"])
            if (
                codons[0][idx] != ref
                or codons[1][idx] != alt
                or hit.get("Allele") != row["Alt"]
                or [i for i in range(3) if codons[0][i] != codons[1][i]] != [idx]
            ):
                bad.append("allele")
    if bad:
        values["status"] = "unsupported_codon" if set(bad) == {"codon"} and valid else "vep_gtf_mismatch"
        return values
    if not valid:
        values["status"] = "vep_gtf_mismatch"
        return values
    affected = [model for model in valid if model["chrom"] == chrom and position in model["starts"]]
    unaffected = {
        (model["gene"], model["chrom"], model["strand"], tuple(sorted(model["starts"])))
        for model in valid
        if not (model["chrom"] == chrom and position in model["starts"])
    }
    values.update(
        status="usable",
        b_log_affected=math.log1p(len(affected)),
        b_fraction=len(affected) / len(valid),
        b_log_unaffected_starts=math.log1p(len(unaffected)),
        b_mane=int(any(hit.get("MANE_SELECT") not in ("", "-", ".", None) for hit in start_hits)),
    )
    return values


def describe_window_93(sequence_93: str, coding_mask: List[bool]) -> Dict[str, Any]:
    require(len(sequence_93) == TOTAL_WIDTH, "93 bp annotation window length mismatch")
    require(len(coding_mask) == CODING_WIDTH, "48 nt coding mask length mismatch")
    seq_coding = sequence_93[UPSTREAM_NT:]
    offsets, unknown, contexts = [], [], []
    for distance in range(3, CODING_WIDTH - 2, 3):
        if not all(coding_mask[distance : distance + 3]):
            continue
        codon = seq_coding[distance : distance + 3]
        if "N" in codon:
            unknown.append(distance)
        elif codon == "ATG":
            offsets.append(distance)
            contexts.append(
                None
                if distance + 3 >= CODING_WIDTH
                or seq_coding[distance - 3] not in "ACGT"
                or seq_coding[distance + 3] not in "ACGT"
                else int(seq_coding[distance - 3] in "AG") + int(seq_coding[distance + 3] == "G")
            )
    first_known = bool(offsets) and not any(distance < offsets[0] for distance in unknown)
    return {
        "r_original_kozak": kozak(sequence_93, UPSTREAM_NT),
        "r_candidate_fraction": 1 if offsets else (None if unknown else 0),
        "r_first_distance_log": math.log1p(offsets[0]) if first_known else None,
        "r_strong_candidate_fraction": 1 if 2 in contexts else (None if unknown or None in contexts else 0),
        "r_first_candidate_kozak": contexts[0] if first_known else None,
        "r_early_candidate_count_log": math.log1p(len(offsets)) if not unknown else None,
        "candidate_distances": offsets,
    }


def prepare_transcript_cache(tid: str, model: Dict[str, Any], fasta: Fasta, cache: Dict[str, Any]):
    if tid in cache:
        return cache[tid]
    tags = model["tags"]
    require("cds_start_NF" not in tags, "incomplete_start_annotation")
    require(
        not model.get("recoding", False) and not any("seleno" in value.lower() for value in tags),
        "unsupported_translation_exception",
    )
    strand = model["strand"]
    exons = sorted(set((start, end) for start, end, _ in model["exon"]), reverse=strand == "-")
    positions = [
        pos
        for start, end in exons
        for pos in (range(start, end + 1) if strand == "+" else range(end, start - 1, -1))
    ]
    require(len(positions) == len(set(positions)), "overlapping_exons")
    index = {pos: i for i, pos in enumerate(positions)}
    starts = sorted(index[pos] for start, end, _ in model["start_codon"] for pos in range(start, end + 1))
    require(len(starts) == 3 and starts == list(range(starts[0], starts[0] + 3)), "start_codon_coordinates")
    start = starts[0]
    stop = {pos for a, b, _ in model["stop_codon"] for pos in range(a, b + 1)}
    cds = {pos for a, b, _ in model["CDS"] for pos in range(a, b + 1)}
    cds_indices = sorted(index[pos] for pos in cds)
    require(cds_indices and cds_indices == list(range(start, cds_indices[-1] + 1)), "CDS_metadata_continuity")
    used = 0
    for a, b, phase_value in sorted(model["CDS"], key=lambda item: min(index[item[0]], index[item[1]])):
        require(str(phase_value) in ("0", "1", "2") and int(phase_value) == (-used) % 3, "CDS_metadata_phase")
        used += b - a + 1
    up_coords = [positions[start - UPSTREAM_NT + k] if (start - UPSTREAM_NT + k) >= 0 else None for k in range(UPSTREAM_NT)]
    down_coords = (positions[start : start + CODING_WIDTH] + [None] * CODING_WIDTH)[:CODING_WIDTH]
    coords = up_coords + down_coords
    seq_ref = fetch_coords(fasta, model["chrom"], coords)
    if strand == "-":
        seq_ref = "".join(reverse_complement(base) for base in seq_ref)
    seq_ref = "".join(base if base in "ACGT" else "N" for base in seq_ref)
    coding_mask = [pos in cds and pos not in stop for pos in down_coords]
    require(all(coding_mask[:3]), "start_not_CDS")
    entry = (model["chrom"].replace("chr", "", 1), strand, index, start, seq_ref, coding_mask)
    cache[tid] = entry
    return entry


def local_transcript_window_93(
    tid: str,
    model: Dict[str, Any],
    row: Dict[str, str],
    hit: Dict[str, str],
    fasta: Fasta,
    tx_cache: Dict[str, Any],
) -> Dict[str, Any]:
    chrom_clean, strand, index, start, seq_ref, coding_mask = prepare_transcript_cache(tid, model, fasta, tx_cache)
    require(chrom_clean == str(row["Chrom"]).replace("chr", "", 1), "chromosome_mismatch")
    require(hit.get("STRAND") == ("1" if strand == "+" else "-1"), "VEP_strand_mismatch")
    mutation = index.get(int(row["Pos"]), -10)
    phase = mutation - start
    require(phase in (0, 1, 2), "variant_outside_start")
    cds_position = hit.get("CDS_position", "")
    protein_position = hit.get("Protein_position", "")
    require(not cds_position or cds_position in ("-", ".") or cds_position == str(phase + 1), "VEP_position_mismatch")
    require(not protein_position or protein_position in ("-", ".") or protein_position == "1", "VEP_position_mismatch")
    transcript_ref = row["Ref"] if strand == "+" else reverse_complement(row["Ref"])
    transcript_alt = row["Alt"] if strand == "+" else reverse_complement(row["Alt"])
    require(
        seq_ref[UPSTREAM_NT : UPSTREAM_NT + 3] == "ATG" and seq_ref[UPSTREAM_NT + phase] == transcript_ref,
        "local_start_REF_mismatch",
    )
    seq_alt = seq_ref[: UPSTREAM_NT + phase] + transcript_alt + seq_ref[UPSTREAM_NT + phase + 1 :]
    require(hit.get("Codons", "").upper() == "ATG/" + seq_alt[UPSTREAM_NT : UPSTREAM_NT + 3], "VEP_codon_mismatch")
    return describe_window_93(seq_alt, coding_mask)


def aggregate_row(
    row: Dict[str, str],
    all_pc: List[Dict[str, str]],
    start_hits: List[Dict[str, str]],
    candidates: List[Dict[str, Any]],
    catalog: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]],
) -> Tuple[Dict[str, Any], str]:
    metadata = catalog_values(row, all_pc, start_hits, catalog)
    values: Dict[str, Any] = {column: None for column in COLUMNS}
    if metadata["status"] != "usable":
        return values, metadata["status"]
    values.update({name: metadata[name] for name in ("b_log_affected", "b_fraction", "b_log_unaffected_starts", "b_mane")})
    valid = [candidate for candidate in candidates if candidate["status"] == "valid"]
    for field in R_FIELDS:
        observed = [candidate[field] for candidate in valid if candidate.get(field) is not None]
        if observed:
            values[field] = sum(observed) / len(observed) if field.endswith("fraction") else statistics.median(observed)
    mane = [candidate for candidate in valid if candidate.get("is_mane")]
    if len(mane) == 1:
        values["mane_window_has_atg"] = mane[0]["r_candidate_fraction"]
        values["mane_window_first_distance_log"] = mane[0]["r_first_distance_log"]
        distance = mane[0]["r_first_distance_log"]
        values["mane_window_first_distance_fraction"] = math.expm1(distance) / CODING_WIDTH if distance is not None else None
    return values, metadata["status"]


def build_all(
    fasta_path: Path,
    gtf_path: Path,
    vep_4383_paths: List[Path],
    old_4383_csv: Path,
    old_clinvar_csv: Path,
) -> None:
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()

    # Load cohorts
    with (PKG / "dataset" / "clinvar159" / "cohort.tsv").open("r", encoding="utf-8-sig", newline="") as h:
        cv_rows = list(csv.DictReader(h, delimiter="\t"))
    require(len(cv_rows) == 159, "expected 159 ClinVar rows")

    with ((PKG / "dataset" / "modeling_4383" / "inputs") / "train.tsv").open("r", encoding="utf-8", newline="") as h:
        tr_rows = list(csv.DictReader(h, delimiter="\t"))
    with ((PKG / "dataset" / "modeling_4383" / "inputs") / "independent_test.tsv").open("r", encoding="utf-8", newline="") as h:
        te_rows = list(csv.DictReader(h, delimiter="\t"))
    m_rows = sorted(tr_rows + te_rows, key=lambda r: int(r["dataset_row"]))
    require(len(m_rows) == 4383 and [int(r["dataset_row"]) for r in m_rows] == list(range(4383)), "expected 4383 modeling rows")

    with old_4383_csv.open("r", encoding="utf-8", newline="") as h:
        m_old = list(csv.DictReader(h))
    require(len(m_old) == 4383, "expected 4383 rows in frozen annotations_48.csv")

    with old_clinvar_csv.open("r", encoding="utf-8", newline="") as h:
        cv_old = list(csv.DictReader(h))
    require(len(cv_old) == 159, "expected 159 rows in frozen ClinVar annotations_48.csv")

    cv_vep = PKG / "dataset" / "clinvar159" / "clinvar159_mane_vep.tsv"
    cv_pc, cv_hits = read_vep_files([cv_vep], cv_rows)
    m_pc, m_hits = read_vep_files(vep_4383_paths, m_rows)

    wanted_tx = set()
    wanted_genes = set()
    for pc, hits in ((cv_pc, cv_hits), (m_pc, m_hits)):
        for hs in hits.values():
            for h in hs:
                if h.get("Feature"):
                    wanted_tx.add(h["Feature"].split(".")[0])
        for hs in pc.values():
            for h in hs:
                g = h.get("Gene", "")
                if g not in ("", "-", "."):
                    wanted_genes.add(stable_id(g))

    models, by_stable, catalog = parse_gtf_single_pass(gtf_path, wanted_tx, wanted_genes)
    fasta = Fasta(fasta_path)
    tx_cache: Dict[str, Any] = {}

    # 1. Build ClinVar159 annotations_93.csv (all 13 columns computed fresh + 0 diffs check on 12 existing cols)
    cv_out = PKG / "dataset" / "clinvar159" / "annotations_93.csv"
    cv_manifest = PKG / "dataset" / "clinvar159" / "annotation_manifest.json"
    cv_records = []
    cv_status_counts = Counter()
    with cv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset_row", "variant_id", *COLUMNS], lineterminator="\n")
        writer.writeheader()
        for row, old in zip(cv_rows, cv_old):
            require(str(row["dataset_row"]) == str(old["dataset_row"]) and row["variant_id"] == old["variant_id"], "ClinVar identity mismatch")
            key = variant_key(row)
            candidates = []
            for hit in cv_hits.get(key, []):
                matches = by_stable.get(stable_id(hit.get("Feature", "")), [])
                item: Dict[str, Any] = {"status": "invalid", "is_mane": False}
                try:
                    require(len(matches) == 1, "GTF_ID_unresolved")
                    tid = matches[0]
                    item.update(
                        local_transcript_window_93(tid, models[tid], row, hit, fasta, tx_cache),
                        status="valid",
                        is_mane=(
                            hit.get("MANE_SELECT") not in ("", "-", ".", None)
                            and "MANE_Select" in models[tid]["tags"]
                        ),
                    )
                except (KeyError, ValueError, IndexError) as exc:
                    item["reason"] = str(exc)
                candidates.append(item)
            values, status = aggregate_row(row, cv_pc.get(key, []), cv_hits.get(key, []), candidates, catalog)
            cv_status_counts[status] += 1
            for col in COLUMNS:
                if col == "r_original_kozak":
                    continue
                v_new = values[col]
                v_old = None if old[col] == "" else float(old[col])
                require((v_new is None) == (v_old is None), f"ClinVar {col} missingness drift at {row['variant_id']}")
                if v_new is not None:
                    require(math.isclose(float(v_new), v_old, rel_tol=1e-12, abs_tol=1e-12), f"ClinVar {col} value drift at {row['variant_id']}")
            rec = {"dataset_row": row["dataset_row"], "variant_id": row["variant_id"]}
            rec.update(values)
            writer.writerow({k: ("" if rec.get(k) is None else rec[k]) for k in ["dataset_row", "variant_id", *COLUMNS]})
            cv_records.append(rec)

    cv_missing = {col: sum(rec.get(col) is None for rec in cv_records) for col in COLUMNS}
    cv_obs_kozak = 159 - cv_missing["r_original_kozak"]
    require(cv_obs_kozak == 149, f"expected 149 observed r_original_kozak in ClinVar159, got {cv_obs_kozak}")
    cv_manifest.write_text(
        json.dumps(
            {
                "rows": len(cv_records),
                "width_nt": TOTAL_WIDTH,
                "upstream_nt": UPSTREAM_NT,
                "coding_width_nt": CODING_WIDTH,
                "columns": list(COLUMNS),
                "missing_by_column": cv_missing,
                "status_counts": dict(cv_status_counts),
                "cohort_sha256": sha256(PKG / "dataset" / "clinvar159" / "cohort.tsv"),
                "fasta_sha256": sha256(fasta_path),
                "gtf_sha256": sha256(gtf_path),
                "vep_sha256": sha256(cv_vep),
                "output_sha256": sha256(cv_out),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[ClinVar159] wrote {cv_out.name}: r_original_kozak observed={cv_obs_kozak}/159 (0 diffs on 12 existing cols)", flush=True)

    # 2. Build Modeling 4,383 annotations_93.csv (preserving 12 frozen cols + computing r_original_kozak for usable rows)
    m_out = (PKG / "dataset" / "modeling_4383" / "annotations13") / "annotations_93.csv"
    m_prep = (PKG / "dataset" / "modeling_4383" / "annotations13") / "PREPARATION.json"
    m_missing = Counter({col: 0 for col in COLUMNS})
    m_usable = 0
    m_obs_kozak = 0
    kozak_dist = Counter()

    with m_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset_row", "variant_id", *COLUMNS], lineterminator="\n")
        writer.writeheader()
        for row, old in zip(m_rows, m_old):
            require(int(old["dataset_row"]) == int(row["dataset_row"]) and old["variant_id"] == row["variant_id"], "4383 identity mismatch")
            out_row = {k: old[k] for k in ["dataset_row", "variant_id", *COLUMNS]}
            is_usable = old["b_log_affected"] != ""
            kozak_val = None
            if is_usable:
                m_usable += 1
                key = variant_key(row)
                observed = []
                for hit in m_hits.get(key, []):
                    matches = by_stable.get(stable_id(hit.get("Feature", "")), [])
                    try:
                        require(len(matches) == 1, "GTF_ID_unresolved")
                        tid = matches[0]
                        win = local_transcript_window_93(tid, models[tid], row, hit, fasta, tx_cache)
                        if win["r_original_kozak"] is not None:
                            observed.append(win["r_original_kozak"])
                    except (KeyError, ValueError, IndexError):
                        pass
                if observed:
                    kozak_val = statistics.median(observed)
                    m_obs_kozak += 1
                    kozak_dist[kozak_val] += 1
            out_row["r_original_kozak"] = "" if kozak_val is None else repr(kozak_val)
            for col in COLUMNS:
                if out_row[col] == "":
                    m_missing[col] += 1
            writer.writerow(out_row)

    require(m_obs_kozak >= 3500, f"unexpectedly low r_original_kozak coverage in 4383: {m_obs_kozak}")
    m_prep.write_text(
        json.dumps(
            {
                "started_utc": started_utc,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.perf_counter() - t0,
                "rows": 4383,
                "usable_rows": m_usable,
                "exact_projection_from_48": True,
                "columns": list(COLUMNS),
                "groups": {
                    "93": {
                        "width_nt": TOTAL_WIDTH,
                        "upstream_nt": UPSTREAM_NT,
                        "coding_width_nt": CODING_WIDTH,
                        "sha256": sha256(m_out),
                        "frozen48_sha256": sha256(old_4383_csv),
                        "missing_by_column": {col: int(m_missing[col]) for col in COLUMNS},
                    }
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[Modeling4383] wrote {m_out.name}: r_original_kozak observed={m_obs_kozak}/4383 "
        f"({m_obs_kozak/4383*100:.2f}%, {m_obs_kozak/m_usable*100:.2f}% of usable={m_usable}); dist={dict(sorted(kozak_dist.items()))}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, default=Path("resources/hg38/hg38.fa"))
    parser.add_argument("--gtf", type=Path, default=Path("resources/gencode50/gencode.v50.annotation.gtf.gz"))
    parser.add_argument(
        "--vep-4383",
        nargs="+",
        type=Path,
        default=[
            PKG / "dataset" / "modeling_4383" / "vep" / "current_3714_vep_biotype.tsv",
            PKG / "dataset" / "modeling_4383" / "vep" / "additional_669_vep_biotype.tsv",
        ],
    )
    parser.add_argument(
        "--old-4383-csv",
        type=Path,
        default=PKG / "dataset" / "modeling_4383" / "annotations13" / "annotations_48.csv",
    )
    parser.add_argument(
        "--old-clinvar-csv",
        type=Path,
        default=PKG / "dataset" / "clinvar159" / "annotations_48.csv",
    )
    args = parser.parse_args()
    build_all(args.fasta, args.gtf, args.vep_4383, args.old_4383_csv, args.old_clinvar_csv)


if __name__ == "__main__":
    main()
