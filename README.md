# StartGATE: interpretable pathogenicity prediction of start-loss variants via coevolution-aware graph attention and transcript correction

StartGATE is a graph-attention framework for predicting the pathogenicity of human start-codon-loss (`start-loss`) single-nucleotide variants. By constructing a unified **93 bp spliced transcript window** (45 bp upstream + start codon 3 bp + 45 bp downstream coding region), StartGATE integrates per-nucleotide representations from three complementary sequence foundation models (**GPN-MSA** with `pos - 64` 128 bp alignment convention, **HyenaDNA**, and **CaLM**) and explicitly models long-range pairwise amino-acid **coevolution edges**, while jointly conditioning internal node representations and graph message passing on **13 transcript-level regulatory and alternative-translation-initiation annotations** (Kozak strength, downstream in-frame `ATG` rescue potential, MANE Select burden).

![StartGATE Framework](StartGATE/figs/StartGATE_framework.png)

## Repository Structure

The source tree contains the following entry points, protocol files and public assets.

```text
StartGATE/
├── main_feature_prepare.py        # CLI entrypoint: build 93 bp windows, 13D annotations, & extract model features
├── main_train_StartGATE.py        # CLI entrypoint: env check, 5x5 nested CV, final refit, & full 6-stage pipeline
├── main_evaluate_ablation.py      # CLI entrypoint: 877 holdout ablations (Tables 6-7) & 14-tool paired comparisons (Fig 2)
├── main_explain_shap.py           # CLI entrypoint: two-level interventional SHAP attribution (Fig 5)
├── main_predict_clinvar159.py     # CLI entrypoint: temporal ClinVar159 inference & external benchmarking (Fig 3)
├── main_scan_single_base.py       # CLI entrypoint: saturated single-base substitution scan & rule generalization (Figs 6-8)
├── run_StartGATE_pipeline.sh      # Shell launcher for multi-GPU end-to-end training and scanning
├── protocol.json                  # Frozen unified-93 (45+3+45) pos-64 experimental protocol constants
├── StartGATE.yml / requirements.txt / LICENSE
│
├── models/                        # Core StartGATE neural architecture & ablation operators
│   ├── StartGATE_backbone.py      # MutationCentricGAT, MutationConditionedGATLayer, AnnotationConditioner
│   ├── StartGATE_training.py      # Graphs Dataset, Model wrapper, training loop, fit & load_fit
│   ├── experiment_config.py       # Frozen hyperparameters & 10 ablation/control configurations
│   └── graph_ablation_ops.py      # Edge/position permutation and star/chain topology ablation transforms
│
├── features/                      # Multi-source sequence feature & 13D transcript annotation pipelines
│   ├── GPN_MSA_feature_prepare.py # Multi-GPU sharded pos-64 GPN-MSA embedding extraction & cache verifier
│   ├── sequence_coevolution_prepare.py # Unified 93 bp GPN-MSA, HyenaDNA, CaLM, & MSA coevolution extractor
│   ├── transcript_annotation_13d.py    # 13D unified 93 bp transcript annotation builder (VEP v116 + GENCODE v50)
│   ├── window_93bp_prepare.py     # 93 bp (45+ATG+45) spliced window geometry constructor
│   ├── feature_cache_loader.py    # SHA-256 verified split feature cache loader & CorrectedArm adapter
│   ├── feature_manifest_93bp.json # Frozen SHA-256 manifests for HyenaDNA, CaLM, and Coevolution arrays
│   └── reference_utils/           # Fast indexed hg38 FASTA, GENCODE GTF transcript mapper, HyenaDNA checks
│
├── src/                           # Training, nested CV, SHAP, ClinVar159, & single-base scan modules
│   ├── common.py                  # Shared paths (REPO_ROOT, DATA_ROOT), metrics (AUROC/AUPR/MCC), JSON/SHA helpers
│   ├── data_loader.py             # Relationship-group gene-disjoint 5x5 nested split loader
│   ├── gpu_scheduler.py           # Multi-GPU VRAM probe & task scheduler
│   ├── nested_cv_evaluator.py     # 5x5 nested cross-validation trainer & per-fold checkpoint auditor
│   ├── multi_gpu_trainer.py       # Concurrent multi-GPU candidate runner
│   ├── candidate_runner.py        # Single-candidate CV & final refit executor
│   ├── final_refit.py / checkpoint_verifier.py / gpn_free_reuse.py / environment_check.py
│   ├── holdout877_ablation.py     # Tables 6-7 holdout evaluator
│   ├── public_tool_comparison.py  # Paired evaluation against 14 public pathogenicity predictors
│   ├── ablation_reporter.py       # Candidate matrix verification & summary tables
│   ├── shap877_attribution.py     # Exact 2^5 coalition + 512-permutation interventional SHAP
│   ├── clinvar159_inference.py / clinvar159_rules_runner.py
│   └── scan_protocol.py / scan_model_adapter.py / scan_substitutions.py / scan_record_worker.py /
│       scan_export_clinvar.py / scan_export_test877.py / scan877_orchestrator.py / scan877_analyzer.py /
│       sensitivity_summarizer.py / rule_validator.py / pipeline_orchestrator.py
│
├── dataset/                       # Public ClinVar159 benchmark & sample input files (no raw HGMD data)
│   ├── sample_variants.tsv / sample_annotations_93.csv
│   └── clinvar159/                # Full ClinVar159 temporal test cohort, annotations, & public tool scores
├── checkpoints/                   # Instructions and checksums for an external final refit
├── results/                       # Verified manuscript summary CSVs (Tables 6-8, Figs 2-5, 8)
├── figs/                          # Paper framework figure (`StartGATE_framework.png`)
└── tests/                         # CPU unit tests for pos-64 geometry, 93 bp annotations, SHAP math, & integrity
```

## Environment

Run commands from the repository root. The GPU workflow targets Linux x86_64, Python 3.10, PyTorch with CUDA 12.1, and an NVIDIA driver compatible with that runtime. Git is required to install the pinned upstream GPN 0.5 source.

```bash
conda env create -f StartGATE.yml
conda activate StartGATE
```

For an existing Python 3.10 environment with a suitable CUDA build of PyTorch, install the Python dependencies with `python -m pip install -r requirements.txt`. Both specifications use version ranges. The external encoders also need the code and weights described below.

## Test a fresh checkout

The public CPU tests exercise the window geometry, transcript annotations, feature-cache validation, SHAP calculations and release assets. Tests that require the licensed cohort or PyTorch skip when that prerequisite is absent.

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The 10 example rows are a subset of the public ClinVar159 cohort. The public tables, 13 annotation columns and restricted training layout are described in [the dataset guide](./dataset/README.md).

## Prepare external resources for GPU runs

| Resource | Default location and contents |
| --- | --- |
| GRCh38 genome | `resources/hg38/hg38.fa` and its matching `.fai` index |
| GENCODE v50 | `resources/gencode50/gencode.v50.annotation.gtf.gz` |
| GPN-MSA | The human GPN-MSA alignment at `resources/GPNMSA/89.zarr.zip` and the local `songlab/gpn-msa-sapiens` model directory at `pretrained/gpn-msa-sapiens/` |
| HyenaDNA | The upstream checkout with `huggingface.py` at `pretrained/hyena-dna/` and the `hyenadna-small-32k-seqlen/` model directory beneath it, including its configuration and `weights.ckpt` |
| CaLM | Install the upstream package and its dependencies. Put the source under `pretrained/CaLM/` and the original checkpoint at `pretrained/CaLM/calm_verified_original.ckpt`. The extractor checks its size and SHA-256. |

Upstream resources are available from [GENCODE](https://www.gencodegenes.org/human/), [GPN](https://github.com/songlab-cal/gpn), [HyenaDNA](https://github.com/HazyResearch/hyena-dna), [HyenaDNA weights](https://huggingface.co/LongSafari/hyenadna-small-32k-seqlen) and [CaLM](https://github.com/oxpig/CaLM).

## Train and evaluate on the independent test set

Exact manuscript reproduction requires the original licensed 4,383-row cohort, frozen split files, manifests and matching base feature caches. The loader checks their byte-level hashes. An HGMD subscription alone does not supply the study-specific split and cache files. Configure their locations as described in [the dataset guide](./dataset/README.md).

With the frozen resources in place, the launcher checks the environment and starts the pipeline. Set `STARTGATE_GPUS` to the available GPU indices. The default is four GPUs.

```bash
export STARTGATE_DATA_ROOT="$PWD/dataset/modeling_4383"
export STARTGATE_BASE_FEATURES="$PWD/features_cache/base_frozen"
export STARTGATE_GPN_FEATURES="$PWD/features_cache/gpn_pos64"
export STARTGATE_RESULTS="$PWD/outputs/startgate_run"
export STARTGATE_GPUS="0 1 2 3"

bash run_StartGATE_pipeline.sh check
bash run_StartGATE_pipeline.sh run --retrain-all-10
bash run_StartGATE_pipeline.sh status
```

The run starts in the background and writes progress to `$STARTGATE_RESULTS/launcher.log`. It extracts or reuses GPN-MSA features, runs gene-disjoint 5 × 5 nested cross-validation, refits on the 3,506 development variants and evaluates the 877 held-out variants. The final refit is under `final/startgate/final/refit/` and independent-test predictions are under `final/startgate/final/independent_test/` in the results directory. Later stages run ablations, attribution and external evaluation.

## Evaluate the public ClinVar159 cohort

This evaluation uses the included 159 variants and annotations, external genome and encoder resources, and a compatible final refit. Supply either your training output or a separately obtained checkpoint bundle. The source checkout contains the [checkpoint file specification and checksums](./checkpoints/README.md).

```bash
CKPT="$PWD/outputs/startgate_run/final/startgate/final/refit"
python main_predict_clinvar159.py full-rules infer \
  --checkpoint "$CKPT" --results "$PWD/outputs/clinvar159_run" --gpus 0 \
  --fasta "$PWD/resources/hg38/hg38.fa" \
  --gtf "$PWD/resources/gencode50/gencode.v50.annotation.gtf.gz" \
  --msa "$PWD/resources/GPNMSA/89.zarr.zip" \
  --gpn-model "$PWD/pretrained/gpn-msa-sapiens" \
  --hyena-root "$PWD/pretrained/hyena-dna" \
  --calm-root "$PWD/pretrained/CaLM" \
  --calm-weights "$PWD/pretrained/CaLM/calm_verified_original.ckpt"
```

The runner writes the evaluation metrics to `outputs/clinvar159_run/clinvar159/inference/metrics.json`.

## Summary of Verified Results
Precomputed summary tables from the final `pos-64` unified-93 evaluation are archived in [`results/`](./results/README.md):
- **877 Independent Test Set**: AUROC `0.9175`, AUPR `0.9166`, SEN `0.9049`, SPE `0.8198`, MCC `0.7304` (decision threshold `0.5`); disabling the 13D transcript correction layer reduces AUPR to `0.8859`, and removing GPN-MSA reduces AUPR to `0.8908`.
- **ClinVar159 Temporal Cohort**: Consistent superiority over all strictly gene-disjoint public baselines; two-level interventional SHAP ranks **Transcript annotations (`1.053`)**, **GPN-MSA (`0.894`)**, and **CaLM (`0.451`)** as top contributors.
- **Saturated Single-Base Scan**: `1–5 nt` proximity (`2.56x` / `2.45x` Top10 enrichment), `+3/+4` Kozak flanking peaks (`54.71%` / `48.95%`), and cross-gene rule recovery (`32.99%` vs. `11.63%` random baseline).

## Citation
If you use StartGATE or our checkpoints/protocols in your research, please cite our manuscript (citation details will be updated upon publication):
```bibtex
@article{StartGATE2026,
  title={StartGATE: Transcript-Conditioned Graph Attention Modeling of Human Pathogenic Start-Loss Variants},
  author={StartGATE Authors},
  journal={Briefings in Bioinformatics},
  year={2026}
}
```
