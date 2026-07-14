<div align="center">

# AV-AND

### Counterfactual Joint-Evidence Auditing for Reliable Audio-Visual Event Localization

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Compute](https://img.shields.io/badge/Compute-CPU--only-2ea44f)](#computational-profile)
[![Dataset](https://img.shields.io/badge/Dataset-AVE-f59e0b)](https://github.com/YapengTian/AVE-ECCV18)
[![Task](https://img.shields.io/badge/Task-Audio--Visual%20Localization-8b5cf6)](#problem)
[![Evaluation](https://img.shields.io/badge/Evaluation-Counterfactual-ec4899)](#counterfactual-audit)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Full-2563eb)](#reproduction)

**Does an audio-visual model genuinely use both modalities—or does one modality silently dominate the prediction?**

AV-AND evaluates and improves joint audio-visual evidence use through modality removal, semantic swaps, temporal shifts, disagreement-aware fusion, and validation-constrained selective gating.

[Overview](#overview) •
[Results](#main-results) •
[Method](#method) •
[Reproduction](#reproduction) •
[Repository Structure](#repository-structure)

</div>

---

<p align="center">
  <img src="outputs/figures_wow/02_tradeoff_eventF1_vs_joint_reliance.png"
       alt="AV-AND joint-reliance trade-off"
       width="94%">
</p>

## TL;DR

Standard audio-visual fusion can retain a seemingly correct event prediction even after one modality is removed or replaced by an incompatible example. Clean accuracy therefore does not necessarily demonstrate genuine joint audio-visual reasoning.

AV-AND introduces a lightweight, CPU-oriented framework that:

- audits dependence on both modalities under controlled counterfactual interventions;
- detects source-video overlap in the official AVE partition;
- provides a group-disjoint evaluation protocol;
- reduces unimodal leakage and cross-modal conflict acceptance;
- preserves competitive clean event localization performance;
- requires no encoder fine-tuning and no GPU computation.

Across official and group-disjoint protocols, **AV-AND v2 Full** reduces mean unimodal leakage by **21.1–23.9 percentage points** and cross-modal conflict acceptance by **38.1–43.9 points**, while preserving clean accuracy and improving event macro-F1.

---

## Overview

Audio-visual event localization identifies events that are simultaneously **audible** and **visible** within a temporal segment.

A conventional fusion model may nevertheless succeed for the wrong reason. For example, it may predict `Bark` from the audio track alone even when the visual stream no longer shows a dog. Similarly, it may preserve an event prediction after audio and visual streams have been paired with semantically incompatible examples.

AV-AND separates two questions:

1. **Is the clean prediction correct?**
2. **Does the prediction require compatible evidence from both modalities?**

The repository implements the complete workflow from dataset auditing to final quantitative and qualitative figures.

---

## Problem

Each AVE video is represented by ten one-second segments. For segment \(t\), separate lightweight probes produce audio and visual class distributions:

\[
p_a(y \mid \mathbf{a}_t),
\qquad
p_v(y \mid \mathbf{v}_t).
\]

A prediction should remain stable under benign changes but should weaken or be rejected when:

- one modality is removed;
- one modality is replaced by an unrelated class;
- audio and video become temporally misaligned;
- the two modalities support incompatible semantic decisions.

The central goal is therefore not only high clean accuracy, but reliable **joint-evidence dependence**.

---

## Main Results

### AV-AND v2 Full versus early concatenation

| Protocol | Method | Accuracy ↑ | Macro-F1 ↑ | Event Macro-F1 ↑ | Mean ULR ↓ | Cross-swap CF-FPR ↓ |
|---|---|---:|---:|---:|---:|---:|
| Official | Concat | 0.667 | 0.685 | 0.705 | 0.717 | 0.985 |
| Official | **AV-AND v2 Full** | **0.668** | **0.707** | **0.719** | **0.478** | **0.546** |
| Group-disjoint | Concat | **0.672** | 0.683 | 0.705 | 0.722 | 0.989 |
| Group-disjoint | **AV-AND v2 Full** | 0.672 | **0.700** | **0.713** | **0.510** | **0.609** |

### Main findings

| Finding | Official | Group-disjoint |
|---|---:|---:|
| Event macro-F1 gain over Concat | +1.4 pp | +0.8 pp |
| Macro-F1 gain over Concat | +2.2 pp | +1.7 pp |
| Mean ULR reduction | −23.9 pp | −21.1 pp |
| Cross-swap CF-FPR reduction | −43.9 pp | −38.1 pp |
| Worst temporal-shift F1 gain | +1.6 pp | +0.9 pp |

The results show that clean performance alone substantially overestimates genuine joint-modality use. Standard fusion methods accept almost all cross-modal conflicts, whereas AV-AND provides a considerably stronger rejection signal without collapsing into an all-background solution.

<p align="center">
  <img src="outputs/figures_wow/03_conflict_rejection.png"
       alt="Cross-modal conflict rejection"
       width="92%">
</p>

---

## Dataset Audit

Experiments use the [Audio-Visual Event dataset](https://github.com/YapengTian/AVE-ECCV18).

The verified local benchmark contains:

| Property | Value |
|---|---:|
| Videos / annotated entries | 4,143 |
| Unique source video IDs | 4,097 |
| Temporal segments | 41,430 |
| Event classes | 28 |
| Background classes | 1 |
| Training entries | 3,339 |
| Validation entries | 402 |
| Test entries | 402 |
| Audio feature shape | `(4143, 10, 128)` |
| Visual feature shape | `(4143, 10, 7, 7, 512)` |
| Label shape | `(4143, 10, 29)` |

All 4,143 label timelines were verified against the official temporal annotations.

### Source-video overlap

The audit identified:

- 45 repeated source video IDs;
- 18 source IDs crossing official train, validation, or test boundaries;
- several duplicated videos associated with related but different labels.

The repository therefore provides two protocols:

| Protocol | Purpose |
|---|---|
| `official` | Direct comparability with the original AVE partition |
| `group` | Strict evaluation with each source video assigned to exactly one subset |

The group-disjoint partition preserves the original `3339 / 402 / 402` sizes and retains all 28 classes in every subset.

---

## Counterfactual Audit

AV-AND evaluates eighteen clean and counterfactual conditions.

### Modality removal

- `audio_remove`
- `visual_remove`

These conditions test whether a fused prediction persists when one source of evidence is absent.

### Cross-class replacement

- audio cross-class swaps with seeds `42`, `43`, and `44`;
- visual cross-class swaps with seeds `42`, `43`, and `44`.

These interventions deliberately create semantic conflict between modalities.

### Same-class replacement

- audio same-class swaps with seeds `42`, `43`, and `44`;
- visual same-class swaps with seeds `42`, `43`, and `44`.

These act as nondestructive controls: the exact instance changes, but the semantic event remains compatible.

### Temporal misalignment

- audio shift by one segment;
- audio shift by two segments;
- audio shift by three segments.

These conditions measure sensitivity to increasingly severe audio-video desynchronization.

---

## Metrics

### Unimodal Leakage Rate

ULR measures how frequently a correct clean audio-visual event prediction survives after one modality has been removed:

\[
\mathrm{ULR}
=
\frac{
\#\{\text{clean predictions retained after modality removal}\}
}{
\#\{\text{eligible clean predictions}\}
}.
\]

Lower values indicate stronger dependence on joint evidence.

### Cross-swap Counterfactual False-Positive Rate

Cross-swap CF-FPR measures how often a model continues accepting an event after one modality has been replaced by an incompatible class.

Lower values indicate stronger conflict awareness.

### Same-Class Retention

Same-class retention evaluates whether predictions remain stable under a semantically compatible instance replacement.

Higher values indicate useful invariance.

### Additional metrics

The pipeline also reports:

- segment accuracy;
- macro-F1;
- event-only macro-F1;
- balanced accuracy;
- expected calibration error;
- Brier score;
- temporal-shift retention;
- worst nondestructive macro-F1;
- destructive rejection accuracy;
- clean event coverage and rejection rate.

---

## Method

### Lightweight modality probes

Visual tensors are spatially pooled from \(7 \times 7 \times 512\) to 512-dimensional vectors. Audio features retain their original 128-dimensional representation.

Deterministic linear probes are trained for:

- audio-only prediction;
- visual-only prediction;
- early audio-visual concatenation.

The frozen representations make the complete benchmark practical on CPU hardware.

### Joint-evidence fusion

AV-AND begins with geometric multimodal fusion:

\[
p_{\mathrm{geo}}(c,t)
=
\sqrt{
p_a(c,t)\,
p_v(c,t)
}.
\]

A disagreement penalty based on Jensen–Shannon divergence gives:

\[
p_{\mathrm{joint}}(c,t)
=
p_{\mathrm{geo}}(c,t)
\exp\left[
-\lambda
D_{\mathrm{JS}}
\left(
p_a(\cdot,t),
p_v(\cdot,t)
\right)
\right].
\]

This suppresses predictions that are confident in only one modality or semantically inconsistent across modalities.

### AV-AND v2 gate

A naive fixed-confidence gate can collapse by rejecting nearly all events. AV-AND v2 avoids this failure through:

- validation-quantile threshold selection;
- explicit modality-agreement information;
- disagreement-aware reliability scoring;
- target event-coverage levels;
- a validation constraint preventing excessive event macro-F1 degradation.

The selected operating point must retain competitive clean event performance while improving rejection of destructive counterfactuals.

---

## Evaluated Methods

The benchmark includes:

| Family | Methods |
|---|---|
| Unimodal | Audio only, Visual only |
| Feature fusion | Concat |
| Score fusion | Average, Product, Max confidence |
| Adaptive fusion | Entropy weighted |
| AV-AND v1 | Geometric, JS, Gate, Full |
| AV-AND v2 | Full, No-JS, No-agreement |

AV-AND v1 is retained to document the failure mode of unconstrained hard gating. AV-AND v2 provides the corrected validation-constrained formulation.

---

## Qualitative Analysis

The qualitative pipeline automatically selects examples illustrating:

- clean prediction rescue;
- successful cross-modal conflict rejection;
- reduced unimodal leakage;
- temporal-shift sensitivity;
- remaining failure cases.

Each timeline contains:

- ground-truth segment labels;
- Concat predictions;
- AV-AND predictions;
- clean and intervened conditions;
- per-segment confidence;
- audio and visual feature-energy traces;
- reliability scores and selected thresholds;
- donor metadata for swap conditions.

<p align="center">
  <img src="outputs/qualitative_wow/00_qualitative_storyboard.png"
       alt="AV-AND qualitative storyboard"
       width="96%">
</p>

---

## Repository Structure

```text
AV-AND/
├── data/
│   ├── cache/                         # Lightweight processed feature cache
│   └── manifests/                     # Audits, splits and dataset manifests
│
├── scripts/
│   ├── 01_audit_and_manifest.py       # Validate AVE files and build manifest
│   ├── 02_make_group_split.py         # Construct group-disjoint partition
│   ├── 03_avand_cpu_pipeline.py       # Baselines and AV-AND v1 experiments
│   ├── 04_avand_v2_cpu.py             # Validation-constrained AV-AND v2
│   ├── 05_make_wow_figures.py         # Quantitative paper figures
│   └── 06_make_qualitative_wow.py     # Qualitative timelines and cases
│
├── outputs/
│   ├── clean_refs/                    # Cached clean reference predictions
│   ├── figures_wow/                   # Quantitative PNG/PDF figures
│   ├── logs/                          # Live experiment logs
│   ├── models/                        # Lightweight trained probe models
│   ├── qualitative_wow/               # Qualitative PNG/PDF figures
│   ├── reports/                       # Aggregate v1 result tables
│   ├── task_results/                  # Per-condition evaluations
│   ├── tuning/                        # Validation tuning artifacts
│   └── v2/                            # AV-AND v2 tuning and reports
│
├── run_avand_cpu.sh                   # Safe foreground v1 launcher
├── run_avand_v2_cpu.sh                # Safe foreground v2 launcher
└── run_qualitative_wow.sh             # Qualitative figure launcher
```

Raw AVE videos and the large downloaded feature files are intentionally excluded from Git.

---

## Requirements

The computational pipeline is deliberately minimal.

```text
Python >= 3.10
NumPy == 1.26.4
h5py == 3.11.0
Matplotlib >= 3.8
```

No GPU-specific library is required.

---

## Data Setup

Clone this repository:

```bash
git clone git@github.com:cataug/AV-AND.git
cd AV-AND
```

Create the lightweight environment used by the launchers:

```bash
python3 -m venv .venv_manifest

.venv_manifest/bin/python -m pip install \
  "numpy==1.26.4" \
  "h5py==3.11.0" \
  "matplotlib>=3.8,<3.9"
```

Clone the official AVE repository:

```bash
mkdir -p external

git clone \
  https://github.com/YapengTian/AVE-ECCV18.git \
  external/AVE-ECCV18
```

Download the official AVE audio and visual features using the links supplied by the dataset authors and place them at:

```text
data/features/audio_feature.h5
data/features/visual_feature.h5
```

Expected shapes:

```text
audio_feature.h5   → (4143, 10, 128)
visual_feature.h5  → (4143, 10, 7, 7, 512)
```

The official annotation files must be available under:

```text
external/AVE-ECCV18/data/
```

Required metadata includes:

```text
Annotations.txt
labels.h5
train_order.h5
val_order.h5
test_order.h5
```

---

## Reproduction

### 1. Audit the dataset

```bash
.venv_manifest/bin/python \
  scripts/01_audit_and_manifest.py
```

Key outputs:

```text
data/manifests/audit_summary.txt
data/manifests/ave_manifest.csv
data/manifests/class_manifest.csv
```

### 2. Construct the group-disjoint split

```bash
.venv_manifest/bin/python \
  scripts/02_make_group_split.py
```

Key outputs:

```text
data/manifests/ave_manifest_group_disjoint.csv
data/manifests/group_train_order.h5
data/manifests/group_val_order.h5
data/manifests/group_test_order.h5
data/manifests/official_cross_split_duplicates.csv
```

### 3. Run the baseline and AV-AND v1 pipeline

```bash
bash run_avand_cpu.sh
```

Equivalent direct invocation:

```bash
.venv_manifest/bin/python \
  scripts/03_avand_cpu_pipeline.py \
  --stage all \
  --max-workers 0
```

### 4. Run AV-AND v2

```bash
bash run_avand_v2_cpu.sh
```

Equivalent direct invocation:

```bash
.venv_manifest/bin/python \
  scripts/04_avand_v2_cpu.py \
  --stage all \
  --max-workers 0
```

### 5. Generate quantitative figures

```bash
.venv_manifest/bin/python \
  scripts/05_make_wow_figures.py
```

### 6. Generate qualitative figures

```bash
bash run_qualitative_wow.sh
```

Equivalent direct invocation:

```bash
.venv_manifest/bin/python \
  scripts/06_make_qualitative_wow.py \
  --protocol group \
  --dpi 260
```

---

## Computational Profile

The project is designed for safe execution on shared CPU servers.

| Stage | Logical runs | New model training |
|---|---:|---:|
| Baseline and AV-AND v1 | 430 | 6 lightweight probes |
| AV-AND v2 | 132 | 0 |
| **Total** | **562** | **6 probes** |

The launchers:

- run in the foreground with live console output;
- do not require `nohup`;
- do not terminate the current shell;
- dynamically select a conservative number of CPU workers;
- preserve completed outputs for resumable execution;
- avoid interference with active GPU workloads.

The evaluation itself consists primarily of NumPy operations over approximately 41,000 temporal segments.

---

## Main Output Files

### Baseline and v1

```text
outputs/reports/main_summary.csv
outputs/reports/all_results.csv
outputs/reports/training_summary.csv
outputs/reports/experiment_counts.json
```

### AV-AND v2

```text
outputs/v2/reports/main_summary.csv
outputs/v2/reports/all_results.csv
outputs/v2/reports/run_manifest.csv
outputs/v2/reports/experiment_counts.json
outputs/v2/tuning/tuning_configs.csv
outputs/v2/tuning/selected_params.json
```

### Figures

```text
outputs/figures_wow/
outputs/qualitative_wow/
```

All headline numbers in this README are derived from the committed aggregate result tables.

---

## Limitations

AV-AND currently uses frozen, precomputed AVE features and lightweight linear probes. The results therefore evaluate fusion and joint-evidence reliability rather than end-to-end representation learning.

The group-disjoint protocol removes exact source-video overlap but does not guarantee independence between semantically or visually related videos.

Selective gating introduces a trade-off: stronger destructive-conflict rejection can reduce retention under benign same-class replacement.

Calibration metrics remain weaker than the clean classification and counterfactual-rejection results; the current claims therefore focus on joint-evidence use rather than probabilistic calibration.

---

---

## Acknowledgements

This project builds on the AVE dataset and the official implementation released by Yapeng Tian, Jing Shi, Bochen Li, Zhiyao Duan, and Chenliang Xu.

- [AVE project repository](https://github.com/YapengTian/AVE-ECCV18)
- [Original ECCV 2018 paper](https://openaccess.thecvf.com/content_ECCV_2018/html/Yapeng_Tian_Audio-Visual_Event_Localization_ECCV_2018_paper.html)

---

<div align="center">

**AV-AND: correct predictions should require compatible evidence from both sound and vision.**

</div>
