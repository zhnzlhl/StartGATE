"""Prepare unified 93 bp (45 + ATG + 45) graph windows for the 159-row ClinVar cohort.

Matches the exact window geometry used during 4,383-variant StartGATE training
(``symmetric15/graph_impl/build_windows.py``): start-codon anchored records place
the target ATG at window indices [45, 46, 47] (flank = 45 nt upstream + 45 nt
downstream), while unresolved-CDS records fall back to a 93 bp genomic window
centered at index 46.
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
import sys
from pathlib import Path
from typing import Any


LENGTH = 93
FLANK = (LENGTH - 3) // 2  # 45
PROTOCOL = "clinvar159_unified_symmetric_codon_93_v1"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cohort(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    require(len(rows) == 159, f"expected 159 cohort rows, got {len(rows)}")
    require([int(row["dataset_row"]) for row in rows] == list(range(159)), "cohort order changed")
    return rows


def load_helpers():
    from features.reference_utils.gencode_transcripts import Fasta, read_gtf  # type: ignore
    from features.reference_utils.window_coord_mapper import Transcript, reverse_complement  # type: ignore

    return Fasta, read_gtf, Transcript, reverse_complement


def base_window(row: dict[str, str], fasta: Any, length: int = LENGTH) -> dict[str, Any]:
    chromosome = row["Chrom"]
    chrom = "chr" + (chromosome[3:] if chromosome.startswith("chr") else chromosome)
    position = int(row["Pos"])
    chromosome_length = fasta.index[chrom][0]
    start = position - length // 2
    coordinates = [p if 1 <= p <= chromosome_length else None for p in range(start, start + length)]
    valid = [p for p in coordinates if p is not None]
    sequence_by_position = {}
    if valid:
        reference = fasta.fetch(chrom, min(valid), max(valid))
        sequence_by_position = dict(zip(range(min(valid), max(valid) + 1), reference))
    sequence_ref = "".join(sequence_by_position.get(p, "N") for p in coordinates)
    mutation = length // 2
    require(sequence_ref[mutation] == row["Ref"], f"FASTA REF mismatch at {row['variant_id']}")
    sequence_alt = sequence_ref[:mutation] + row["Alt"] + sequence_ref[mutation + 1 :]
    observed = [p is not None and base in "ACGT" for p, base in zip(coordinates, sequence_ref)]
    order = [mutation] + list(range(mutation - 1, -1, -1)) + list(range(mutation + 1, length))
    flank = [node for node in range(1, length) if observed[order[node]]]
    return {
        "protocol": PROTOCOL,
        "length_nt": length,
        "transcript_id": "",
        "representation_mode": "genomic_unresolved_cds",
        "chrom": chrom,
        "strand": "+",
        "target_reference_aa_position": None,
        "mutation_window_index": mutation,
        "mutation_codon_position": None,
        "transcript_ref": row["Ref"],
        "transcript_alt": row["Alt"],
        "sequence_ref": sequence_ref if all(observed) else None,
        "sequence_alt": sequence_alt if all(observed) else None,
        "sequence_ref_masked": sequence_ref,
        "sequence_alt_masked": sequence_alt,
        "complete_window": all(observed),
        "missing_left": sum(p is None for p in coordinates[: mutation + 1]),
        "missing_right": sum(p is None for p in coordinates[mutation + 1 :]),
        "transcript_positions": [None] * length,
        "genomic_positions": coordinates,
        "regions": ["unresolved_cds" if p is not None else "missing_genomic_context" for p in coordinates],
        "nucleotide_observed_mask": observed,
        "cds_codon_indices": [None] * length,
        "cds_phases": [None] * length,
        "coding_tokens": [],
        "calm_token_indices": [-1] * length,
        "calm_coding_mask": [False] * length,
        "calm_ref_coding_sequence": "",
        "calm_alt_coding_sequence": "",
        "graph_node_window_indices": order,
        "graph_signed_positions": [index - mutation for index in order],
        "graph_node_calm_token_indices": [-1] * length,
        "graph_node_observed_mask": [observed[index] for index in order],
        "edge_index": [[0, node] for node in flank] + [[node, 0] for node in flank],
        "edge_flank_nodes": flank * 2,
    }


def transcript_window(row: dict[str, str], tx: Any, reverse_complement: Any, length: int = LENGTH) -> dict[str, Any]:
    require(length == LENGTH, "expected 93 bp length")
    flank_nt = (length - 3) // 2  # 45: 45 + ATG + 45 = 93
    genomic_position = int(row["Pos"])
    mutation_transcript_index = tx.transcript_index(genomic_position)
    phase = mutation_transcript_index - tx.cds_start
    require(phase in (0, 1, 2), f"variant is outside the start codon: {row['variant_id']}")
    lower = tx.cds_start - flank_nt
    indices = list(range(lower, lower + length))
    transcript_positions = [index if 0 <= index < len(tx.sequence) else None for index in indices]
    genomic_positions = [tx.genomic_position(index) for index in indices]
    sequence_ref = "".join(tx.sequence[index] if index is not None else "N" for index in transcript_positions)
    transcript_ref = row["Ref"] if tx.strand == "+" else reverse_complement(row["Ref"])
    transcript_alt = row["Alt"] if tx.strand == "+" else reverse_complement(row["Alt"])
    mutation = flank_nt + phase
    require(mutation == mutation_transcript_index - lower, "mutation index mismatch")
    require(sequence_ref[flank_nt : flank_nt + 3] == "ATG", f"start codon not at [45,46,47]: {row['variant_id']}")
    require(sequence_ref[mutation] == transcript_ref, f"transcript REF mismatch at {row['variant_id']}")
    sequence_alt = sequence_ref[:mutation] + transcript_alt + sequence_ref[mutation + 1 :]
    observed = [index is not None and base in "ACGT" for index, base in zip(transcript_positions, sequence_ref)]
    regions = [tx.region(index) for index in indices]
    codon_indices = [
        (index - tx.cds_start) // 3
        if index is not None and tx.cds_start <= index < tx.cds_end
        else None
        for index in indices
    ]
    phases = [
        (index - tx.cds_start) % 3 if codon is not None and index is not None else None
        for index, codon in zip(indices, codon_indices)
    ]
    token_indices = [-1] * length
    tokens = []
    for codon in sorted({value for value in codon_indices if value is not None}):
        token_window = [index for index, value in enumerate(codon_indices) if value == codon]
        if len(token_window) != 3 or token_window != list(range(token_window[0], token_window[0] + 3)):
            continue
        if not all(observed[index] and phases[index] in (0, 1, 2) for index in token_window):
            continue
        if [phases[index] for index in token_window] != [0, 1, 2]:
            continue
        token = {
            "cds_codon_index": codon,
            "reference_aa_position": codon + 1,
            "window_indices": token_window,
            "genomic_positions": [genomic_positions[index] for index in token_window],
            "ref": "".join(sequence_ref[index] for index in token_window),
            "alt": "".join(sequence_alt[index] for index in token_window),
        }
        for index in token_window:
            token_indices[index] = len(tokens)
        tokens.append(token)
    require(token_indices[mutation] >= 0 and tokens[token_indices[mutation]]["window_indices"] == [flank_nt, flank_nt + 1, flank_nt + 2],
            f"target codon misaligned at {row['variant_id']}")
    order = [mutation] + list(range(mutation - 1, -1, -1)) + list(range(mutation + 1, length))
    flank = [node for node in range(1, length) if observed[order[node]]]
    return {
        "protocol": PROTOCOL,
        "length_nt": length,
        "transcript_id": tx.transcript_id,
        "representation_mode": "start_codon_anchored",
        "chrom": tx.chrom,
        "strand": tx.strand,
        "target_reference_aa_position": 1,
        "mutation_window_index": mutation,
        "mutation_codon_position": phase + 1,
        "transcript_ref": transcript_ref,
        "transcript_alt": transcript_alt,
        "sequence_ref": sequence_ref if all(observed) else None,
        "sequence_alt": sequence_alt if all(observed) else None,
        "sequence_ref_masked": sequence_ref,
        "sequence_alt_masked": sequence_alt,
        "complete_window": all(observed),
        "missing_left": sum(index is None for index in transcript_positions[: mutation + 1]),
        "missing_right": sum(index is None for index in transcript_positions[mutation + 1 :]),
        "transcript_positions": transcript_positions,
        "genomic_positions": genomic_positions,
        "regions": regions,
        "nucleotide_observed_mask": observed,
        "cds_codon_indices": codon_indices,
        "cds_phases": phases,
        "coding_tokens": tokens,
        "calm_token_indices": token_indices,
        "calm_coding_mask": [index >= 0 for index in token_indices],
        "calm_ref_coding_sequence": "".join(token["ref"] for token in tokens),
        "calm_alt_coding_sequence": "".join(token["alt"] for token in tokens),
        "graph_node_window_indices": order,
        "graph_signed_positions": [index - mutation for index in order],
        "graph_node_calm_token_indices": [token_indices[index] for index in order],
        "graph_node_observed_mask": [observed[index] for index in order],
        "edge_index": [[0, node] for node in flank] + [[node, 0] for node in flank],
        "edge_flank_nodes": flank * 2,
    }


def prepare(
    cohort: Path,
    fasta_path: Path,
    gtf_path: Path,
    output: Path,
    manifest: Path,
    length: int = LENGTH,
    group: str = "clinvar159",
    partition: str = "temporal_test",
) -> dict[str, Any]:
    require(length == LENGTH, "this unified package freezes a 93 bp graph window")
    rows = read_cohort(cohort)
    Fasta, read_gtf, Transcript, reverse_complement = load_helpers()
    fasta = Fasta(fasta_path)
    wanted = {
        value
        for row in rows
        for value in row.get("mane_start_transcripts", "").split(";")
        if value
    }
    models, _ = read_gtf(gtf_path, {value.split(".")[0] for value in wanted})
    transcript_cache = {}
    records = []
    representation_counts = {"start_codon_anchored": 0, "genomic_unresolved_cds": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            transcript_id = next((value for value in row.get("mane_start_transcripts", "").split(";") if value), "")
            record = None
            if transcript_id and transcript_id in models:
                try:
                    if transcript_id not in transcript_cache:
                        transcript_cache[transcript_id] = Transcript.from_model(transcript_id, models[transcript_id], fasta.fetch)
                    record = transcript_window(row, transcript_cache[transcript_id], reverse_complement, length)
                except (KeyError, ValueError):
                    record = None
            if record is None:
                record = base_window(row, fasta, length)
            record.update(
                dataset_row=int(row["dataset_row"]),
                variant_id=row["variant_id"],
                Label=int(row["Label"]),
                group=group,
                partition=partition,
                original_chrom=row["Chrom"],
                original_pos=int(row["Pos"]),
                original_ref=row["Ref"],
                original_alt=row["Alt"],
            )
            representation_counts[record["representation_mode"]] += 1
            records.append(record)
            handle.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
    result = {
        "protocol": PROTOCOL,
        "window_anchor": "symmetric_codon_45_3_45",
        "rows": len(records),
        "length_nt": length,
        "group": group,
        "partition": partition,
        "representations": representation_counts,
        "cohort_sha256": sha256(cohort),
        "fasta_sha256": sha256(fasta_path),
        "gtf_sha256": sha256(gtf_path),
        "output_sha256": sha256(output),
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--gtf", type=Path, required=True)
    parser.add_argument("--length", type=int, default=LENGTH)
    parser.add_argument("--group", default="clinvar159")
    parser.add_argument("--partition", default="temporal_test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.cohort, args.fasta, args.gtf, args.output, args.manifest, args.length, args.group, args.partition), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
