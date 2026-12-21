# StartGATE Verified Paper Results (`pos-64` Unified-93 Protocol)

| File | Manuscript Table / Figure | Description |
| --- | --- | --- |
| `paired_metrics_877_strict_genedisjoint.csv` | Figure 2, Table S8 | Paired AUROC/AUPR comparison against 14 public tools on the 877 independent test set (`StartPred`/`StartCLR` strictly gene-disjoint) |
| `paired_metrics_clinvar159.csv` | Figure 3, Table S10 | Paired AUROC/AUPR comparison on the ClinVar159 external temporal cohort (`n = 121–159`) |
| `table6_input_ablation_877.csv` | Table 6, Figure 4A | 5-configuration input sequence representation ablation on the 877 independent test set |
| `table7_correction_ablation_877.csv` | Table 7, Figure 4B | 13-dim transcript annotation correction & structural control comparisons on the 877 independent test set |
| `shap_summary_modalities.csv` | Figure 5A, Table S5 | Exact 2^5 = 32 coalition interventional SHAP mean `|SHAP|` across 5 input groups (`n = 877`) |
| `shap_summary_annotations13.csv` | Figure 5B, Table S5 | 512-permutation antithetic interventional SHAP ranking across all 13 active transcript annotations |
| `rule_validation_877.csv` | Table 8, Figure 8A | Gene-disjoint discovery/validation Top10 sensitivity recovery across coarse-to-fine rules (`n = 877`, 526 relation groups) |
| `rule_validation_clinvar159.csv` | Table 8, Figure 8B | External replication of Top10 sensitive-position rule generalization on ClinVar159 (`n = 159`) |
