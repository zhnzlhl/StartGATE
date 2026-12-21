# StartGATE Dataset Directory

## Included Public Data
- `clinvar159/`: Complete public temporal external test cohort (**ClinVar159**, n = 159 start-loss SNVs with GRCh38 coordinates, MANE VEP v116 annotations, unified 93 bp 13D transcript annotations `annotations_93.csv`, SHA-256 manifest `annotation_manifest.json`, and 14 public predictor comparison scores `full_scores.csv`).
- `sample_variants.tsv`: 10-variant example input table showing the expected TSV schema.
- `sample_annotations_93.csv`: Corresponding 13D unified 93 bp transcript annotations (`13/13 active`) for the 10 sample variants.

## Restricted Main Modeling Cohort (`dataset/modeling_4383/`)
The main 4,383-variant benchmark (3,506 gene-disjoint development + 877 independent test) includes curated pathogenic start-loss variants from **HGMD Professional 2023.03** (`Initiation`, `DM`/`DM?`). Per HGMD licensing terms, raw HGMD variant rows cannot be redistributed in this public repository.

The 10-row examples match rows in the public ClinVar159 files. The training loader expects the original frozen inputs, including the study-specific group assignments and receipts. Set `STARTGATE_DATA_ROOT` to the directory with this layout. The default is `dataset/modeling_4383/`.

```text
modeling_4383/
├── inputs/
│   ├── train.tsv
│   ├── independent_test.tsv
│   ├── fixed_split.json
│   ├── nested_splits.json
│   ├── verification.json
│   └── graph/
│       ├── PREPARATION.json
│       └── windows/windows_93.jsonl.gz
├── annotations13/
│   ├── annotations_93.csv
│   └── PREPARATION.json
└── public_inputs_887/
    ├── all_887_scores.csv
    ├── paired_membership.csv
    └── paired_summary.tsv
```

The last directory supplies comparator inputs for the 877-sample evaluation. The pipeline also requires the frozen HyenaDNA, CaLM and coevolution arrays, each with its `COMPLETE.json` under `$STARTGATE_BASE_FEATURES/93/{hyena,calm,coevolution}/`. These must match the committed feature manifest. The pipeline can build the GPN-MSA cache from the supplied windows and external resources. The two example files illustrate the public cohort schema and are too small to exercise the frozen training protocol.

## 13 Unified 93 bp Transcript Annotations
1. `b_log_affected`: `log(1 + n_affected_protein_coding_transcripts)`
2. `b_fraction`: fraction of transcript starts affected
3. `b_log_unaffected_starts`: `log(1 + n_unaffected_distinct_starts)`
4. `b_mane`: binary indicator whether MANE Select transcript is affected
5. `r_original_kozak`: original start Kozak score from `-3` and `+4` positions in the unified 93 bp window (`0/1/2`)
6. `r_candidate_fraction`: fraction of affected transcripts carrying a downstream in-frame `ATG` in the 48 nt coding segment
7. `r_first_distance_log`: `log(1 + d)` distance to first downstream candidate `ATG`
8. `r_strong_candidate_fraction`: fraction of transcripts with strong-Kozak downstream candidate `ATG`
9. `r_first_candidate_kozak`: Kozak score of first downstream candidate `ATG`
10. `r_early_candidate_count_log`: `log(1 + n_early_candidates)`
11. `mane_window_has_atg`: whether MANE Select 48 nt window contains downstream in-frame `ATG`
12. `mane_window_first_distance_log`: `log(1 + d)` in MANE Select 48 nt window
13. `mane_window_first_distance_fraction`: `d / 48` normalized coding distance in MANE Select
