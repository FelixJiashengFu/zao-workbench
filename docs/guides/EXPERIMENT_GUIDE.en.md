# ZAO Molecular Workbench Hands-On Experiment Guide (From Quickstart to Publication Benchmarks)

[简体中文](EXPERIMENT_GUIDE.md) | **English** | [Back to Home](../../README.en.md)

This hands-on guide walks you through running real molecular representation, QSAR property modeling, scaffold anti-leakage audits, 4D scaffold-hopping virtual screening, and publication-grade ablation experiments using the **ZAO Molecular Workbench (Desktop GUI)**, **CLI recipes (`examples/`)**, and **Python API**. All examples use verified datasets bundled under `examples/data/`.

> **Recommended Companion**: To inspect how ZAO transforms SMILES through 10-conformer generation, dual-branch `3D EGNN + 2D GIN`, and Boltzmann weighting into 2,048-d embeddings, open the offline [2D Panoramic Architecture Explorer](../architecture/zao_architecture_2d.html) or [3D Stereo Architecture Explorer](../architecture/zao_architecture_3d.html).

---

## Table of Contents

1. [Before You Start: Mental Model & Experiment Roadmap](#1-before-you-start-mental-model--experiment-roadmap)
2. [Step 0: Data Preparation & Preflight Audit (Anti-Leakage)](#2-step-0-data-preparation--preflight-audit-anti-leakage)
3. [Experiment 1 (Beginner · Desktop GUI): 4D Encoding & Chemical Space Exploration](#3-experiment-1-beginner--desktop-gui-4d-encoding--chemical-space-exploration)
4. [Experiment 2 (Desktop GUI): Continuous Property QSAR Modeling & Inference](#4-experiment-2-desktop-gui-continuous-property-qsar-modeling--inference)
5. [Experiment 3 (Scientific Hygiene · Desktop GUI): Scaffold Splitting & Leakage Audit](#5-experiment-3-scientific-hygiene--desktop-gui-scaffold-splitting--leakage-audit)
6. [Experiment 4 (Publication-Grade · CLI): Unseen-Scaffold Holdout & ZAO Ablation](#6-experiment-4-publication-grade--cli-unseen-scaffold-holdout--zao-ablation)
7. [Experiment 5 (Drug Discovery · CLI + GUI): Large-Library Streaming & 4D Scaffold Hopping](#7-experiment-5-drug-discovery--cli--gui-large-library-streaming--4d-scaffold-hopping)
8. [Experiment 6 (Advanced · Python API): Linear Probes, Multimodal Fusion & Paper Checklist](#8-experiment-6-advanced--python-api-linear-probes-multimodal-fusion--paper-checklist)
9. [Parameter Cheat Sheet & Troubleshooting Playbook](#9-parameter-cheat-sheet--troubleshooting-playbook)

---

## 1. Before You Start: Mental Model & Experiment Roadmap

### 1.1 What ZAO Excels At vs. What It Is NOT

**SyntheticGestalt ZAO** is a **frozen 4D multi-conformer small-molecule foundation model** (222.7M parameters) that aggregates 10 3D conformers per molecule via Boltzmann energy weighting into a **2,048-dimensional embedding**.

| Best-Fit Use Cases (ZAO Strengths) | Out-of-Scope Tasks (Do Not Misuse) |
| :--- | :--- |
| **3D-sensitive ADMET & physicochemical properties** (aqueous solubility logS, BBB penetration, permeability, clearance) | **Protein-ligand docking or co-folding** (ZAO takes small-molecule SMILES only, no protein pocket input) |
| **4D conformer-driven scaffold hopping & hit expansion** (finding 2D-dissimilar molecules with similar 3D/4D pharmacophore geometry) | **De novo molecule generation or retrosynthesis** (ZAO is a frozen encoder, not a generator) |
| **Small-to-medium medicinal chemistry QSAR** (hundreds to tens of thousands of compounds via SVM + LightGBM ensemble) | **Ultra-small fragments (`MW ≤ 100 Da`) or macrocycles/peptides/PROTACs (`MW ≥ 1,000 Da` or `> 100` atoms incl. H)** |
| **Multimodal feature fusion** (concatenating 2,048-d ZAO vectors with protein, assay, or phenotypic features) | **Organometallics or exotic elements lacking MMFF94 parameters** (returns `NaN`) |

### 1.2 Experiment Selection Flowchart

```mermaid
flowchart TD
    Start["Start a ZAO Experiment"] --> Q0{"Run Preflight QC First<br/>(examples/preflight_check.py)"}
    Q0 --> Q1{"What is your primary goal?"}
    Q1 -->|"Explore 4D similarity & PCA space (10–3,000 mols)"| E1["Experiment 1: GUI 'Encode & Explore'"]
    Q1 -->|"Quick QSAR regression/classification & inference"| E2["Experiment 2: GUI 'Train & Predict'"]
    Q1 -->|"Audit scaffold concentration & export leakage-free splits"| E3["Experiment 3: GUI 'Scaffold Split'"]
    Q1 -->|"Publication benchmark: Holdout + Ablation + Imbalanced ROC-AUC"| E4["Experiment 4: CLI 'rigorous_benchmark_ablation.py'"]
    Q1 -->|"100k–1M library encoding + 4D scaffold-hopping screen"| E5["Experiment 5: CLI 'stream_encode_library.py + scaffold_hopping_screen.py'"]
    Q1 -->|"Linear probes / multimodal fusion / XGBoost & PyTorch"| E6["Experiment 6: Python API 'ZAOTransformer + Pipeline'"]
```

### 1.3 Dual-Engine & Hardware Selection

The workbench lets you switch between the **Windows Native Engine** and the **WSL2 `nvMolKit` Full-GPU Engine**:

| Hardware Profile | Recommended Route | Safe Default Parameters |
| :--- | :--- | :--- |
| **RTX 2080 8GB (Turing, CC 7.5) + 16GB RAM** | **Windows Native** for small sets (`< 500` mols); **WSL2 Full-GPU** for ≥1k molecules | `batch_size=16`, `chunk_size=200` (WSL2) / `500` (Win), `n_jobs=4` (FP32) |
| **RTX 3090 / 4090 / A100 / H100 (CC ≥ 8.0, 24GB+)** | **WSL2 / Linux native `zao[gpu]`** | Automatic `bfloat16`; `batch_size=128–256`, `chunk_size=2000–10000` |

> [!TIP]
> Switching to **WSL2 Full-GPU** in the top bar automatically unloads any cached Windows GPU model and clears CUDA memory so two processes never compete for 8GB VRAM. Click **`释放显存` (Unload VRAM)** anytime between runs.

---

## 2. Step 0: Data Preparation & Preflight Audit (Anti-Leakage)

Running a 1-second preflight check before training prevents 90% of downstream errors and accidental data leakage.

### 2.1 Input Formats

- **`.csv` files**: Must have a header row with a SMILES column (ideally named `smiles`; otherwise selectable in the GUI mapper or via `--smiles-col` in CLI). Training datasets also require a numeric or categorical target column.
- **`.smi` / `.txt` files**: One molecule per line as `SMILES` or `SMILES Name` (whitespace-separated; blank lines and `#` comments are ignored). When pasting directly into GUI textareas, both `Name,SMILES` (comma-separated) and `SMILES Name` (space-separated) are supported.

### 2.2 Why Salt-Form Deduplication Matters

Internally, ZAO calls `standardize_smiles()` to strip salts/solvents and neutralize charges. Different salt forms of the same compound (e.g., sodium salt vs. free acid) collapse to the exact same canonical parent SMILES. If left deduplicated, one salt can end up in Train and the other in Test, causing **silent data leakage**.

### 2.3 Running `examples/preflight_check.py`

Three verified, ready-to-run teaching datasets are bundled under `examples/data/`:
- [`examples/data/esol_demo_24.csv`](../../examples/data/esol_demo_24.csv): 24 classic drugs with aqueous solubility (`logS`) for regression.
- [`examples/data/cns_bbb_demo_30.csv`](../../examples/data/cns_bbb_demo_30.csv): 30 FDA-approved drugs labeled for blood-brain barrier penetration (`bbb_class`: `1` = CNS+, `0` = peripheral).
- [`examples/data/demo_library.smi`](../../examples/data/demo_library.smi): 52 approved drugs for streaming encoding and 4D virtual screening demos.

Run the audit in PowerShell:

```powershell
# 1. Audit the 24-molecule ESOL regression dataset
.\.venv\Scripts\python.exe examples\preflight_check.py `
  --input examples\data\esol_demo_24.csv --smiles-col smiles --target-col logS

# 2. Audit your own CSV and export a deduplicated, ZAO-eligible clean CSV with scaffolds
.\.venv\Scripts\python.exe examples\preflight_check.py `
  --input your_dataset.csv --smiles-col smiles --name-col name --target-col y `
  --save-clean outputs\your_dataset_clean.csv
```

Verified output on `esol_demo_24.csv`:

```text
=== ZAO Preflight Audit: esol_demo_24.csv ===
Total rows:           24
RDKit-valid SMILES:   24 (100.0%)
ZAO-eligible rows:    24 (100.0%)
Unique parent mols:   24 (colliding parent groups: 0)
Unique scaffolds:     generic=14 | murcko=17
Largest generic cluster: 6/24 (25.0%)
Recommended max CV folds (generic scaffold): 5
```

> [!NOTE]
> **Static Preflight vs. Live 3D Conformer Generation**: `preflight_check.py` validates `100 < MW < 1,000 Da`, `atoms_with_h ≤ 100`, and static MMFF94 parameter availability in under 1 second. A tiny fraction of molecules (e.g., unusual tautomers or strained rings) may still fail 3D conformer embedding or exceed the `[-300, 3000] kcal/mol` energy window at runtime and return `NaN`, which ZAO handles row-by-row.

---

## 3. Experiment 1 (Beginner · Desktop GUI): 4D Encoding & Chemical Space Exploration

**Goal**: Inspect ZAO domain eligibility visually, generate 2,048-d 4D embeddings, and explore molecular relationships via **Cosine Similarity Heatmaps** and **2D PCA Chemical Space Plots**.

### Walkthrough

1. **Launch the Workbench**: Double-click **`ZAO 分子工作台`** on your Desktop (or run `.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765`).
2. **Load Molecules** on Tab 1 (`分子编码与分析`):
   - Select a built-in preset (e.g., `经典小分子药物 (8 个)` or `激酶抑制剂 (6 个)`) and click **`载入示例`**;
   - Or click **`导入 .csv / .smi 文件`** and select `examples/data/demo_library.smi`.
3. **Live Structure & Domain Preview**: The preview grid automatically renders RDKit 2D structures (up to the first 36 molecules) alongside MW, explicit-H atom count, and eligibility badges.

![Molecule Encoding & Structure Preview](../screenshots/01-encode-preview.png)

4. **Select Engine & Run**:
   - Keep **`Windows 原生`** for small batches (`< 500` molecules), or switch to **`WSL2 全 GPU`** (`chunk_size` auto-adjusts to `200`).
   - Keep `num_conformers=10`, `batch_size=16`, `n_jobs=4`, set an output prefix (e.g. `kinase_demo`), and click **`开始编码`**.
5. **Inspect & Export**:
   - Check the telemetry strip (`有效分子`, `总耗时`, `峰值显存`, `构象后端`).
   - Hover over cells in the **Cosine Similarity Heatmap** to inspect pairwise 4D cosine scores, and hover over points in the **2D PCA Plot** to inspect molecular clustering and explained variance.
   - Click **`下载 .npy`** (recommended float32 matrix for Python) or **`下载 .csv`** (`name, smiles, zao0..zao2047`).

![WSL2 GPU Encoding Results & PCA](../screenshots/02-encode-results.png)

---

## 4. Experiment 2 (Desktop GUI): Continuous Property QSAR Modeling & Inference

**Goal**: Train a scaffold-grouped `ZAORegressor` / `ZAOClassifier` (Optuna-tuned SVM + LightGBM ensemble) and predict new molecules in the GUI.

### Walkthrough

1. Open Tab 2 (`性质预测建模`).
2. **Load Training Data**:
   - Click **`载入 ESOL 水溶性示例 (24 分子)`** on the left card;
   - Or click **`导入训练 CSV`** (e.g., `examples/data/cns_bbb_demo_30.csv`), map `SMILES 列` and `目标标签列 (y)`, and click **`确认列`**.
3. **Configure Parameters**:
   - **`模型保存名称`**: e.g. `esol_solubility_model` (saved as `models/<name>.joblib`).
   - **`任务类型`**: `回归 (ZAORegressor)` for continuous targets or `分类 (ZAOClassifier)` for discrete labels.
   - **`Optuna 调参次数 (n_trials)`**: `10` for quick smoke tests; `30–100` for serious modeling.
   - **`骨架折数 (cv)`**: Default `5` (must be `≤` unique generic scaffolds in your training set).
   - **`启用 ZAO 4D 表征`**: Checked by default (uncheck to run a quick classical-only baseline in the GUI).
   - **`自动优选特征块 (search_blocks)`**: Checked by default. `default_features()` combines `zao` (always retained) with `ecfp`, `fcfp`, `atom_pair`, `torsion`, `avalon`, `maccs`, `erg`, `rdkit` (plus `mordred` if checked), letting Optuna select the optimal feature blocks independently for `kernel (SVM)` and `trees (LightGBM)`.
   - **`启用 Mordred 1,613 维描述符`**: Unchecked by default to save RAM and runtime on 16GB machines.
4. Click **`开始训练模型`**.

![Property Modeling & Prediction](../screenshots/03-train-predict.png)

> [!IMPORTANT]
> **Scientific Guardrail — Read CV Scores, Not Just the Parity Plot!**
> The **CV scores** (`kernel` / `trees` across scaffold-grouped folds) measure real generalization to unseen scaffolds. The **Parity Plot** shows in-sample fit on the training set—on small sets (`n=24`), training $R^2$ looks artificially optimistic. Always run an unseen-scaffold holdout benchmark ([Experiment 4](#6-experiment-4-publication-grade--cli-unseen-scaffold-holdout--zao-ablation)) before drawing scientific conclusions.

5. **Predict New Molecules (Right Card)**:
   - Select your saved model from `选择本地模型`, paste new SMILES, click **`开始预测`**, and export the results via **`下载预测 CSV`**.

---

## 5. Experiment 3 (Scientific Hygiene · Desktop GUI): Scaffold Splitting & Leakage Audit

**Goal**: Audit scaffold concentration and lock a leakage-free Train/Test or K-fold split CSV before comparing competing models.

### Walkthrough

1. Open Tab 3 (`骨架划分工具`).
2. Click **`载入骨架对比示例 (12 分子)`** or paste your own SMILES list.
3. Choose scaffold definition & split mode:
   - **`generic` (carbon skeleton, stricter)**: Strips heteroatoms to carbon and bond orders to single bonds (e.g., pyridine and benzene collapse to the same 6-membered ring), preventing congeneric series leakage.
   - **`murcko` (preserves heteroatoms & bond orders)**: Retains ring heteroatoms and aromaticity.
   - **`GroupKFold`** vs. **`GroupShuffleSplit`**: Generates K-fold CV assignments or a single Train/Test split.
4. Click **`执行划分`** and inspect the Top 16 scaffold structures and **`最大骨架簇占比`**:
   - If the largest cluster exceeds **25%**, scaffold CV folds may become unbalanced.
   - Click **`导出划分 CSV`** to save `name, smiles, scaffold, split` under `outputs/`.

![Scaffold Splitting Tool](../screenshots/04-scaffold-split.png)

---

## 6. Experiment 4 (Publication-Grade · CLI): Unseen-Scaffold Holdout & ZAO Ablation

For rigorous papers and production benchmarks, use [`examples/rigorous_benchmark_ablation.py`](../../examples/rigorous_benchmark_ablation.py), which adds unseen-group holdout evaluation, `zao=True` vs. `zao=False` ablation, disk feature caching (`--cache-dir`), custom `--scoring`, `--timeout`, and `--random-state`.

### 6.1 Experiment 4A: Regression & `ZAO vs. Classical` Ablation

```powershell
.\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
  --csv examples\data\esol_demo_24.csv `
  --smiles-col smiles --target-col logS `
  --task regression --n-trials 5 --cv 5 `
  --ablation --cache-dir .zao_cache `
  --batch-size 16 --n-jobs 4
```

Verified output:
```text
Dataset: 24 total | train=19 | unseen-group holdout=5

[ZAO + Classical] (8.7s)
  Inner CV scores: {'kernel': -1.8233, 'trees': -3.4804}
  Selected blocks: {'kernel': ['zao', 'fcfp', 'atom_pair', 'avalon'], 'trees': ['zao', 'atom_pair', 'maccs', 'erg', 'rdkit']}
  Holdout metrics: {'n_test': 5, 'r2': -0.5555, 'rmse': 1.509, 'mae': 1.2635, 'spearman_r': -0.7}

[Classical Baseline (zao=False)] (0.5s)
  Inner CV scores: {'kernel': -1.5907, 'trees': -3.4804}
  Selected blocks: {'kernel': ['ecfp', 'fcfp', 'avalon', 'maccs', 'rdkit'], 'trees': ['ecfp', 'torsion', 'erg', 'rdkit']}
  Holdout metrics: {'n_test': 5, 'r2': -0.4163, 'rmse': 1.44, 'mae': 1.216, 'spearman_r': -0.3}
```

> [!TIP]
> **How to Interpret This**: `esol_demo_24.csv` (19 train / 5 holdout) is a 9-second smoke-test walkthrough dataset—with only 19 training molecules, high-dimensional embeddings cannot generalize well (`r2 < 0`). For real benchmarks, use datasets with **≥ 200–1,000+ compounds**, `--n-trials 50..100`, `--timeout 600`, and report both inner CV and holdout `rmse`, `mae`, `r2`, and `spearman_r`.

### 6.2 Experiment 4B: Classification & Imbalanced Bioassays (`roc_auc` / `average_precision`)

On imbalanced bioassays (1–5% hit rate), default `accuracy` is misleading. Always pass `--scoring roc_auc` or `--scoring average_precision`. `rigorous_benchmark_ablation.py` uses **`StratifiedGroupKFold`** for classification holdout splits so class balance is preserved across unseen scaffolds, and exports `prob_pos` for Enrichment Factor (`EF@1%` / `EF@5%`) calculations:

```powershell
.\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
  --csv examples\data\cns_bbb_demo_30.csv `
  --smiles-col smiles --target-col bbb_class `
  --task classification --scoring roc_auc `
  --n-trials 5 --cv 5 --ablation --cache-dir .zao_cache `
  --batch-size 16 --n-jobs 4 `
  --save-model models\bbb_ablation.joblib `
  --save-preds outputs\bbb_holdout_preds.csv
```

*(Note: `cns_bbb_demo_30.csv` is a 30-drug teaching walkthrough that finishes in ~15s.)*

### 6.3 Experiment 4C: Temporal or Assay-Batch Split (`--group-col`)

Pass `--group-col assay_batch` (or synthesis date/series ID) to evaluate prospective temporal generalization instead of scaffold grouping.

### 6.4 Experiment 4D: GPU Reproducibility Protocol

Because `nvMolKit` GPU conformer generation is not bit-for-bit deterministic, always pass `--cache-dir .zao_cache` and `--random-state 42` so all ablation arms share the exact same precomputed feature matrix.

---

## 7. Experiment 5 (Drug Discovery · CLI + GUI): Large-Library Streaming & 4D Scaffold Hopping

**Goal**: Stream-encode compound libraries with constant host RAM, then screen for **4D scaffold-hopping hits** (high 4D ZAO cosine, low 2D ECFP4 Tanimoto).

### 7.1 Step 1: Constant-Memory Streaming Encoding (`examples/stream_encode_library.py`)

```powershell
# Windows native (CPU conformers + CUDA inference)
.\.venv\Scripts\python.exe examples\stream_encode_library.py `
  --input examples\data\demo_library.smi `
  --output-prefix outputs\demo_lib_zao `
  --backend cpu --batch-size 16 --chunk-size 200 --n-jobs 4
```

For **100k–1M+ libraries**, run in **WSL2 Full-GPU** with `nvMolKit`:

```bash
~/zao-workspace/.venv/bin/python examples/stream_encode_library.py \
  --input /mnt/c/path/to/your_large_library.smi \
  --output-prefix /mnt/c/path/to/library_zao \
  --backend gpu --batch-size 16 --chunk-size 200 --n-jobs 4
```

*(Or use ZAO's built-in CLI: `zao encode library.smi -o embeddings.npy`.)*
Verified output on `demo_library.smi`: `Done in 8.66s | valid=52/52 | failed=0 | peak_vram=3735.1 MiB`, writing `outputs/demo_lib_zao.npy` (`(52, 2048)`) and `outputs/demo_lib_zao_index.csv`.

### 7.2 Step 2: 4D Scaffold-Hopping Screen (`examples/scaffold_hopping_screen.py`)

Querying the EGFR inhibitor **Gefitinib** against `demo_lib_zao.npy`:

```powershell
.\.venv\Scripts\python.exe examples\scaffold_hopping_screen.py `
  --query "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1" `
  --library-npy outputs\demo_lib_zao.npy `
  --library-index outputs\demo_lib_zao_index.csv `
  --top-k 10 --output-csv outputs\demo_gefitinib_screen.csv
```

Verified top-4 hits:
```text
Rank  Name                 ZAO_4D  ECFP4_2D   Hop  SMILES
   1  Sildenafil           0.7333    0.1635   YES  ...
   2  Lapatinib            0.7310    0.3168   YES  ...
   3  Pravastatin          0.6822    0.0631     -  ...
   4  Erlotinib            0.6575    0.4079     -  ...
```

*(Pass multiple `--query "SMI1" "SMI2"` strings with `--fuse max` or `--fuse mean` for multi-hit expansion.)*

### 7.3 Interpreting the 4D ZAO × 2D ECFP4 Quadrant

| Quadrant | ZAO 4D Cosine | ECFP4 2D Tanimoto | Medicinal Chemistry Interpretation |
| :--- | :--- | :--- | :--- |
| **I. R-Group Analog** | High | High (`> 0.35`) | E.g., `Erlotinib` (`0.6575 / 0.4079`), shares the 4-anilinoquinazoline core (series optimization) |
| **II. True Scaffold Hop (`Hop=YES`)** | **High (`≥ 0.70`)** | **Low (`≤ 0.35`)** | E.g., `Lapatinib` (`0.7310 / 0.3168`), distinct 2D topology yet high 4D similarity—**top priority for scaffold hopping** |
| **III. 3D Conformational Cliff** | Low (`< 0.60`) | High | Similar 2D graph, but substituents flip the 3D conformer/electrostatics |
| **IV. Unrelated** | Low | Low | Discard |

### 7.4 Step 3: Visual Verification in the GUI

Import the top hits from `outputs/demo_gefitinib_screen.csv` alongside your query into GUI **Tab 1 (`Encode & Explore`)** to visually inspect 2D structures, PCA clustering, and pairwise cosine similarities.

---

## 8. Experiment 6 (Advanced · Python API): Linear Probes, Multimodal Fusion & Paper Checklist

### 8.1 Snippet A: Zero-Leakage Pure-ZAO 4D Linear Probe

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from zao import ZAOTransformer, scaffold_groups

tf = ZAOTransformer(device="cuda", conformer_backend="cpu", batch_size=16, n_jobs=4)
X_all = tf.transform(smiles_list)
valid = ~np.isnan(X_all[:, 0])

X = X_all[valid]
y = np.asarray(targets, dtype=float)[valid]
groups = scaffold_groups([s for s, ok in zip(smiles_list, valid) if ok], scaffold="generic")

# Fit StandardScaler strictly inside each CV fold to prevent leakage
pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
scores = cross_validate(
    pipe, X, y, groups=groups, cv=GroupKFold(n_splits=5),
    scoring=("r2", "neg_root_mean_squared_error"),
)
print("5-fold Scaffold CV R2:", scores["test_r2"].mean(), "±", scores["test_r2"].std())
```

### 8.2 Snippet B: Custom `FeatureUnion` with External Multimodal Features

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FeatureUnion
from zao import ZAORegressor, ZAOTransformer, MorganTransformer, RDKitDescriptorTransformer

class ExternalFeatureLookup(BaseEstimator, TransformerMixin):
    def __init__(self, lookup_dict):
        self.lookup_dict = lookup_dict
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        import numpy as np
        return np.vstack([self.lookup_dict[s] for s in X]).astype(np.float32)
    def get_feature_names_out(self, input_features=None):
        dim = len(next(iter(self.lookup_dict.values())))
        return [f"ext_{i}" for i in range(dim)]

features = FeatureUnion([
    ("zao", ZAOTransformer(device="cuda", batch_size=16, n_jobs=4)),
    ("ecfp", MorganTransformer(n_jobs=4)),
    ("rdkit", RDKitDescriptorTransformer(n_jobs=4)),
    ("protein_assay", ExternalFeatureLookup(my_assay_dict)),
])
model = ZAORegressor(features=features, n_trials=50, cv=5, cache_dir=".zao_cache")
model.fit(train_smiles, train_y)
```

### 8.3 Snippet C: Direct `.npy` Downstream Modeling (XGBoost / PyTorch)

Load `outputs/demo_lib_zao.npy` via `np.load(...)`, mask valid rows with `~np.isnan(X[:, 0])`, and pass the `(N_valid, 2048)` `float32` matrix directly to XGBoost, CatBoost, or a PyTorch MLP.

### 8.4 Paper-Ready Experimental Reporting Checklist

- [ ] **Deduplication**: Ran `preflight_check.py` to remove salt/charge-neutralized parent collisions.
- [ ] **Leakage-Free Splits**: Used `scaffold_groups(..., scaffold="generic")` or `--group-col` (temporal/assay) for unseen-group holdout evaluation.
- [ ] **Domain Coverage Reported**: Disclosed `valid / total` ZAO eligibility rate and handling of filtered rows.
- [ ] **Task-Matched Metrics**: Reported `RMSE`, `MAE`, `R²`, and `Spearman r` for regression; `ROC-AUC`, `PR-AUC`, and `EF@1%/5%` for imbalanced classification.
- [ ] **Ablation & Variance**: Reported mean ± SD across folds/seeds against the `zao=False` classical baseline.
- [ ] **License Compliance**: Disclosed **SG-TVAR-1.0** terms (internal evaluation & academic research only; no weight redistribution).

---

## 9. Parameter Cheat Sheet & Troubleshooting Playbook

### 9.1 Parameter Reference

| Parameter | GUI Tab | CLI Flag | Default | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| `num_conformers` | Tab 1 | `--num-conformers` | `10` | Official pretrained setting is `10`; keep `10` unless testing conformer sensitivity |
| `batch_size` | Tab 1 / 2 | `--batch-size` | `16` | **Keep `16` on 8GB VRAM**; `128–256` on 24GB+ CC ≥ 8.0 GPUs |
| `chunk_size` | Tab 1 | `--chunk-size` | `200` / `500` | `200` for WSL2 GPU conformers; `500` for Windows CPU conformers |
| `n_jobs` | Tab 1 / 2 | `--n-jobs` | `4` | **Keep `4` on 16GB RAM** to avoid RDKit/Mordred memory spikes |
| `n_trials` | Tab 2 | `--n-trials` | `10` / `50` | `5–10` for smoke tests; `50–100` (with `--timeout`) for final models |
| `cv` | Tab 2 / 3 | `--cv` | `5` | Must be `≤` unique generic scaffolds in training set |
| `scoring` | *(CLI only)* | `--scoring` | `None` | Always set `roc_auc` or `average_precision` on imbalanced classification |
| `cache_dir` | *(CLI only)* | `--cache-dir` | `None` | Always set (e.g. `.zao_cache`) for ablations and repeated tuning |

### 9.2 Troubleshooting (Top 10 Issues)

1. **CUDA Out of Memory**: Keep `batch_size=16, chunk_size=200`, click **`释放显存` (Unload VRAM)** in the top bar, and avoid running Windows + WSL2 CUDA jobs simultaneously.
2. **Some Molecules Return `NaN`**: Expected for molecules failing `100 < MW < 1,000 Da`, `atoms_with_h ≤ 100`, MMFF94 coverage, or the `[-300, 3000] kcal/mol` energy filter. Run `examples/preflight_check.py` first.
3. **Insufficient Unique Scaffolds for `cv`**: Lower `cv` to `≤` unique scaffolds, or inspect scaffold diversity with `preflight_check.py`.
4. **`WSL2 全 GPU` Button Disabled**: Verify `~/zao-workspace/.venv` and `zao[gpu]` inside WSL2 Ubuntu, then click **`刷新全部状态`** in Tab 4 (`System & Files`).
5. **Hugging Face 401/403 Auth Error**: Accept `SG-TVAR-1.0` on [`syntheticgestalt/zao`](https://huggingface.co/syntheticgestalt/zao) and run `hf auth login`.
6. **Memory Spike with Mordred**: Keep `n_jobs ≤ 4` or leave Mordred unchecked unless specifically required.
7. **High Accuracy on Imbalanced Assay Yet Poor Screening**: Switch to `rigorous_benchmark_ablation.py --scoring roc_auc` and rank by `prob_pos`.
8. **Tiny Numerical Drift Across GPU Runs**: `nvMolKit` GPU conformer generation is non-deterministic; encode once to `.npy` or use `--cache-dir`.
9. **High Parity Plot $R^2$ vs. Poor Test Predictions**: Parity Plot shows training fit only; evaluate generalization via **CV scores** and unseen-scaffold holdout.
10. **Cross-Engine Model Loading**: The workbench tracks the training engine in `.meta.json` and routes predictions automatically; keep `zao`/`scikit-learn`/`lightgbm` versions aligned between Windows and WSL2.
