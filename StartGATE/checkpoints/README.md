# StartGATE Final Pretrained Checkpoints

The Git release contains this file guide. Keep the weights and companion files locally. The reference checksums below identify the frozen final StartGATE refit trained on the complete gene-disjoint development cohort (`n = 3,506`, seed `20230226`, unified 93 bp window + `pos-64` GPN-MSA + 13D transcript annotation correction).

| File | Description | SHA-256 |
| --- | --- | --- |
| `StartGATE_final_model.pt` | PyTorch `state_dict` of frozen `Model` (`MutationCentricGAT` + `AnnotationConditioner`) | `ff046adeb81957fbe956883242b19e6c981384ae87a2c845f39e260794360a31` |
| `normalization.json` | Training-fold GPN-MSA (768-dim) & 13D annotation imputation/standardization statistics | `31f0955ba2a749d40c1e5c49b65fc7406ded308c8ce4fc2785f33b5f29b23667` |
| `FIT.json` | Training hyperparameters, scope (`train_count=3506`), and selected rounds | `e72233b7245a7ea7fd1fc29e13c52bc52afcc211b4fc0ebcd0565d8cc42341d4` |
| `history.csv` | Epoch-by-epoch training loss history during final refit | `0f46ef7812b67ff1a169c624af61ddd6e83c38c4f18acab3ee41d556c8bf6659` |

Place the weights, `normalization.json` and `FIT.json` in one directory and pass that directory to `--checkpoint`. A new training run writes `model.pt` to `final/startgate/final/refit/`. The loader accepts either weight filename.
