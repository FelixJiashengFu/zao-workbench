# ZAO Molecular Workbench (ZAO 分子工作台)

[简体中文](README.md) | **English**

[![CI](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/FelixJiashengFu/zao-workbench?display_name=tag&sort=semver)](https://github.com/FelixJiashengFu/zao-workbench/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20WSL2-lightgrey.svg)

📖 **Hands-On Guide**: [ZAO Experiment Guide (From Quickstart to Publication Benchmarks)](docs/guides/EXPERIMENT_GUIDE.en.md)

**v0.6.0 is available.** See structured progress, cancel async jobs, reconnect after reload, pass results between panels, replay history, and get parameter recommendations. This release also improves chart interaction, table paging, background polling, and keyboard navigation. See the [changelog](CHANGELOG.md).

🌐 **v0.5.0 released**: offline Chinese / English (`中 / EN`) UI toggle in the top bar covering all 9 workbench modules and all 17 Theory & Formulas sections (`?lang=zh|en`), plus macOS ExFAT AppleDouble (`._*`) filtering and `HF_HUB_CACHE` / `HF_HOME` external-cache detection → [Changelog](CHANGELOG.md)

🔭 **v0.4.0 released**: similarity search / virtual screening, chemical-space clustering with MaxMin diversity picking, a visible job queue with persistent run history, and a dark-glass interface matching [Yejian PDF](https://github.com/FelixJiashengFu/Yejian-PDF) → [screenshots](#v04-search-clustering-queue-and-the-yejian-glass-interface)

📐 **Theory & Formulas (new in v0.3)**: a new in-app tab explains, in 17 sections, the math from SMILES to a 2,048-d vector, scaffold splitting, downstream modelling and EGMOF diffusion sampling — rendered offline, every formula labelled by how far it can be trusted → [in-app preview & contents](#in-app-theory--formulas-tab-new-in-v03) · [Markdown edition: THEORY.md](docs/THEORY.md)

A local desktop GUI workbench for **SyntheticGestalt ZAO** (a 4D multi-conformer small-molecule foundation model), launched as a standalone borderless app window. Runs on **Windows** (native engine, with one-click switching to the **WSL2 `nvMolKit` full-GPU engine**) and on **macOS** (CPU, with automatic Apple Silicon MPS acceleration).

---

## Key Features

1. **Dual-Engine Dispatch & VRAM Protection**
   - **Windows Native Engine**: Multi-threaded RDKit CPU conformer generation + NVIDIA CUDA neural inference.
   - **WSL2 Full-GPU Engine**: Calls `nvMolKit` inside WSL2 Ubuntu for GPU-accelerated 3D conformer generation and neural inference.
   - **Automatic VRAM Isolation**: Switching to the WSL2 engine automatically unloads any cached Windows GPU model and clears CUDA memory. Live GPU VRAM/temperature and host RAM telemetry are displayed in the top bar alongside **`Unload VRAM`** (`释放显存`) and **`Shutdown`** (`关闭服务`) controls.

2. **Nine Workbench Modules**
   - **Encode & Explore**: Load presets, import `.csv`/`.smi`, or paste SMILES; live-render RDKit 2D structures while validating MW (`100–1,000 Da`), atom count (`≤ 100` incl. H), and MMFF94 force-field coverage; export 2,048-d `.npy`/`.csv` embeddings and inspect interactive **Cosine Similarity Heatmaps** & **2D PCA Chemical Space Plots**.
   - **Similarity Search & Virtual Screening (new in v0.4)**: every encode output (`outputs/*.npy` + same-name `.csv`) and every large library streamed by [`stream_encode_library.py`](examples/stream_encode_library.py) (`<prefix>.npy` + `<prefix>_index.csv`) becomes a searchable embedding library. Query with a library member or a brand-new SMILES and get the Top-K cosine neighbours with 2D structures, similarity bars and a CSV export.
   - **Clustering & Diversity Picking (new in v0.4)**: k-means++ on L2-normalised embeddings (best of several restarts), with a representative molecule per cluster, mean in-cluster cosine and a cosine silhouette score; MaxMin greedy picking then selects a mutually distant subset. Exports a CSV with cluster labels.
   - **Train & Predict (`ZAORegressor` / `ZAOClassifier`)**: Import training CSVs or load the built-in **24-molecule ESOL aqueous solubility dataset**, run scaffold-grouped CV + Optuna hyperparameter & feature-block search (SVM + LightGBM ensemble), and predict new molecules from saved models.
   - **Scaffold Split (`scaffold_groups`)**: Compare `generic` (carbon skeleton) vs `murcko` scaffolds, run `GroupKFold` or `GroupShuffleSplit`, inspect Top scaffold 2D structures & max cluster share, and export split CSVs.
   - **MOF Inverse Design & Linker Bridge (`EGMOF` / `egmof-rs`)**: Invoke the zero-Python standalone Rust ONNX engine `egmof-rs` in a subprocess (auto-releasing ZAO GPU memory), extract and chemically cap known (248-BB catalog) and novel SELFIES organic linkers, forward them into ZAO for 4D PCA, solubility screening, or scaffold deduplication, and optionally build `.cif` crystals in an isolated EGMOF Python environment; each capped linker is flagged with a `-COOH` cap confidence derived from how its parent MOF's metal nodes connect (see [EGMOF Integration Guide](docs/guides/EGMOF_INTEGRATION.md)).
   - **Theory & Formulas (new in v0.3)**: a searchable 17-section explainer — conformers & MMFF94, EGNN / GIN, Boltzmann ensemble pooling, PCA & scaffold splitting, SVM + LightGBM, EGMOF's DDPM / DDIM & WMSE, `[Lr]` capping… Every formula carries a *matches the code / standard form / from the architecture diagram* badge, one section embeds an interactive temperature slider for the Boltzmann weights, and `#theory` / `#th-<section>` deep links work.
   - **Queue & History (new in v0.4)**: model-bound tasks (encode / train / predict / EGMOF) run first-in-first-out; a top-bar capsule and a bottom progress line show what is running and waiting. Every finished run is written to `jobs/history/`, survives restarts, and can be filtered by kind and status with its parameters and downloadable outputs.
   - **System & Files**: Monitor dual-engine health, EGMOF engine status, saved models, and `outputs/` artifacts.

3. **Yejian-style Glass Interface (redesigned in v0.4), Light / Dark Themes & Bilingual UI (new in v0.5)**
   - Night is a deep-navy starfield and day is pale blue-grey paper; the top bar and sidebar are floating frosted capsules with coral as the single accent. Molecules sit on warm paper plates so they stay legible at night.
   - The theme toggle follows the system preference by default and remembers your choice; `?theme=dark` / `?theme=light` overrides it temporarily. Heatmap and scatter colours follow the theme.
   - **Offline Chinese / English Switcher (`中 / EN`)**: Toggle between Simplified Chinese and English directly from the top-bar capsule across all 9 modules, live charts, queue/history, and all 17 Theory & Formulas sections; saved to `localStorage` (`zao-lang`) and overridable via `?lang=zh` / `?lang=en` with zero external assets.
   - Honours `prefers-reduced-motion`, falls back to opaque panels where `backdrop-filter` is unsupported, and ships print styles.

---

## Live Usage Screenshots

### 1. Real-Time Molecule Structure & Domain Validation
![Molecule Encoding & Structure Preview](docs/screenshots/01-encode-preview.png)

### 2. WSL2 `nvMolKit` Full-GPU Encoding & Chemical Space Visualization
![WSL2 GPU Encoding Results & PCA](docs/screenshots/02-encode-results.png)

### 3. Property Modeling & New Molecule Prediction (`ZAORegressor`)
![Property Modeling & Prediction](docs/screenshots/03-train-predict.png)

### 4. Scaffold Splitting & Leakage Check (`scaffold_groups`)
![Scaffold Splitting Tool](docs/screenshots/04-scaffold-split.png)

---

## v0.4: Search, Clustering, Queue and the Yejian Glass Interface

> Screenshots were produced with the test stand-in encoder (a 2,048-bit Morgan fingerprint in place of the ZAO vector, so they can be taken without GPU weights). The UI and workflow are real; the similarity numbers are illustrative and will differ with real ZAO weights.

### Similarity Search & Virtual Screening

Pick a library, query with a member (here Aspirin) or a new SMILES, and get neighbours ranked by cosine similarity:

![Similarity search: query molecule and Top-K hits](docs/screenshots/10-similarity-search.png)

> Checked on `demo_lib_zao`, a 52-molecule library streamed with the real ZAO weights: Caffeine's nearest neighbour is Theophylline, one methyl group away (cosine 0.878); everything else sits around 0.3.

### Clustering & MaxMin Diversity Picking

The PCA projection is coloured by cluster (the first 8 clusters use colour-blind-validated categorical colours; any more fold into "Other"); click a legend entry to focus one cluster. The right panel lists cluster sizes and representatives; below is the MaxMin diverse subset:

![k-means clustering, cluster overview and MaxMin picks](docs/screenshots/11-cluster-maxmin.png)

### Queue & History

One encode job running with another waiting behind it: the top-bar capsule shows the current job and waiting count, the sidebar badge counts both, and a Yejian-style progress line runs along the bottom. History rows expand to show parameters and output files:

![Job queue and run history](docs/screenshots/12-queue-history.png)

The current development version supports cancelling async jobs, viewing structured progress, and reconnecting after a page reload. Encode, search, cluster, and train results can be passed to downstream panels. History entries with replay data can be loaded back into a panel or rerun. Encode, train, and cluster panels show parameter suggestions, and training CSV preflight provides scaffold and scoring guidance.

### Day and Night

| Day · paper glass | Night · starfield glass |
| --- | --- |
| ![Day theme](docs/screenshots/13-glass-light.png) | ![Encode results in the night theme](docs/screenshots/14-glass-dark-encode.png) |

---

## In-App "Theory & Formulas" Tab (new in v0.3)

The sixth tab of the workbench explains the math behind every step: 50+ formula blocks covering conformer generation, EGNN / GIN, Boltzmann ensemble pooling, PCA, scaffold splitting, SVM + LightGBM, EGMOF diffusion sampling and `[Lr]` capping. **Formulas are rendered offline with the browser's native MathML** (no CDN, no build step), with keyword search, a scroll-following table of contents and `#theory` / `#th-<section>` deep links. The same content is available as Markdown / LaTeX in [`docs/THEORY.md`](docs/THEORY.md) (Chinese text with an English summary).

![Theory tab overview: legend, table of contents and section 0](docs/screenshots/07-theory-overview.png)

### The Pipeline at a Glance

```mermaid
flowchart TB
    subgraph S0["STAGE 0 · physical conformer generation (no AI)"]
        direction LR
        A["SMILES"] --> B["Domain filter<br/>MW 100–1000 · ≤100 atoms"] --> C["ETKDGv3 + MMFF94<br/>K = 10 conformers"]
    end
    subgraph S1["STAGE 1 · per-conformer dual-branch encoder"]
        direction LR
        D["3D EGNN ⊕ 2D GIN"] --> E["64-Query pooling<br/>RBF distance-bias Transformer"]
    end
    subgraph S2["STAGE 2 · conformer-ensemble aggregation"]
        direction LR
        F["Boltzmann weighting<br/>T = 1.0"] --> G["6-layer Transformer<br/>d = 2048"]
    end
    S0 --> S1 --> S2 --> H(["2,048-d 4D vector"])
    H --> I["SVM + LightGBM<br/>property prediction"]
    H --> J["PCA · scaffold hopping<br/>virtual screening"]
    H --> K["EGMOF linkers<br/>ZAO screening"]
```

### Every Formula States How Far You Can Trust It

Illustrative sketches that merely *look* like source code are the classic failure mode of scientific docs, so each formula block carries a badge in its top-right corner:

| Badge | Meaning |
| --- | --- |
| 🟢 **Matches the code** (与代码一致) | Maps one-to-one onto this repository's source and can be checked under each section's "source location" chips (tests verify that every cited function exists) |
| 🔵 **Standard form** (标准形式) | The textbook / original-paper form that ZAO or a third-party library implements in spirit; the exact parameterisation is whatever their source says |
| 🟠 **From the architecture diagram** (依架构图整理) | A sketch derived from the official 2D architecture diagram and docs — **not** a line-by-line transcription of the `zao` source |

### The 17 Sections

| § | Section | Main formulas |
| --- | --- | --- |
| 0 | From SMILES to a 2,048-d 4D representation: the four-stage pipeline | Overall mapping, where the 222.7 M parameters live, FP32 weight size |
| 1 | Chemical-domain constraints & standardisation | Encodability criterion |
| 2 | Conformer generation & MMFF94 energies | MMFF94 terms, bond stretch (cubic / quartic corrections), buffered electrostatics, heavy-atom RMSD |
| 3 | 3D branch: E(3)-equivariant GNN (EGNN) | Edge message, equivariant coordinate update, invariant node update, equivariance constraint |
| 4 | 2D branch: Graph Isomorphism Network (GIN) | GIN aggregation (Xu et al., 2019) |
| 5 | 64-Query substructure cross-attention & geometric centroids | Attention pooling, centroid distance matrix |
| 6 | RBF distance-bias attention & single-conformer vector | 16-centre Gaussian RBF expansion, distance-biased attention |
| 7 | Boltzmann weighting & the 6-layer ensemble Transformer | Softmax energy weights, Post-Norm, GELU, per-layer parameter count (6 × 33,576,960 = 201,461,760), **interactive demo** |
| 8 | Representation geometry: L2 norm, cosine similarity, PCA | Norm, cosine heatmap, PCA & explained-variance ratio |
| 9 | Bemis–Murcko scaffold splitting & leakage control | Scaffold definition, grouping constraint, max-cluster share |
| 10 | Downstream models: SVM + LightGBM soft voting & Optuna | ε-SVR, RBF kernel, second-order objective & split gain, soft voting, TPE |
| 11 | Metrics | R² / RMSE / MAE, accuracy & weighted F1, ROC-AUC (CLI) |
| 12 | 4D scaffold-hopping screen | Tanimoto, cos ≥ 0.70 ∧ Tanimoto ≤ 0.35, streaming-memory estimate |
| 13 | EGMOF conditional diffusion & WMSE screening | DDPM forward process & closed form, DDIM sampling, WMSE |
| 14 | `[Lr]` attachment-point capping & confidence | Capping rule, PORMAKE attachment geometry, confidence |
| 15 | VRAM, precision & batch-size trade-offs | Weight memory P × b, BF16 vs FP32 |
| 16 | Glossary & references | Quick glossary, 12 references |

### Interactive Demo: Boltzmann Weights

Section 7 embeds a temperature slider: watch the weights of 10 conformers and the effective conformer count `N_eff = exp(H)` change with T (the demo energies are made-up numbers; `T = 1.0` is the default stated in the official architecture diagram).

![Interactive Boltzmann temperature demo](docs/screenshots/08-theory-boltzmann-demo.png)

### Dark Theme

The top bar gains a theme toggle: it follows the system `prefers-color-scheme` by default, stores your choice in the browser, and can be overridden with `?theme=dark` / `?theme=light`. The theme only swaps CSS variables and changes no existing behaviour.

![EGNN section in dark theme](docs/screenshots/09-theory-dark.png)

---

## ZAO Panoramic Technical Architecture (2D + 3D)

Self-contained, **100% offline-ready** interactive architecture explorers are included under [`docs/architecture/`](docs/architecture/) (supporting Light/Dark mode, `EN / 中文` language switching, and click-to-inspect tensor shapes & parameter counts):

### 1. 2D Panoramic Architecture & Tensor Dataflow
End-to-end flow from SMILES standardization, `nvMolKit`/RDKit 10-conformer generation, dual-branch `3D EGNN + 2D GIN`, 64-query pooling, and Boltzmann energy weighting to the 6-layer 2,048-d Ensemble Transformer (**90.47%** of all 222.7M parameters) and downstream workflows:

![ZAO 2D Panoramic Architecture](docs/screenshots/05-architecture-2d-en.png)

👉 Interactive offline file: [docs/architecture/zao_architecture_2d.html](docs/architecture/zao_architecture_2d.html)

### 2. 3D Stereo Architecture 360° Orbit Demo
3D model scaled by exact parameter counts, highlighting the 201.46M-parameter 6-layer backbone Transformer relative to the lightweight geometric encoders, complete with 3D signal-flow particles:

![ZAO 3D Architecture 360 Orbit](docs/screenshots/06-architecture-3d-orbit-en.gif)

👉 Interactive offline file (drag to orbit 360°, scroll to zoom, switch camera presets): [docs/architecture/zao_architecture_3d.html](docs/architecture/zao_architecture_3d.html)

---

## Hands-On Experiment Guide (6 Standard Workflows)

Not sure where to start? Read our complete [**Hands-On Experiment Guide (`EXPERIMENT_GUIDE.en.md`)**](docs/guides/EXPERIMENT_GUIDE.en.md), backed by 3 ready-to-run teaching datasets under [`examples/data/`](examples/data/) (`esol_demo_24.csv`, `cns_bbb_demo_30.csv`, `demo_library.smi`) and the dataset audit tool [`examples/preflight_check.py`](examples/preflight_check.py):

| Stage | Tool | Goal | Jump To |
| :--- | :--- | :--- | :--- |
| **Step 0 · Preflight QC** | `examples/preflight_check.py` | Check SMILES/MW/MMFF94 coverage, salt-form collisions, and scaffold concentration | [Sec 2: Data & Preflight Audit](docs/guides/EXPERIMENT_GUIDE.en.md#2-step-0-data-preparation--preflight-audit-anti-leakage) |
| **Exp 1 · Explore** | Desktop GUI Tab 1 | Live 2D domain check, 4D encoding, Cosine Heatmap & 2D PCA chemical space | [Sec 3: 4D Encoding & Space](docs/guides/EXPERIMENT_GUIDE.en.md#3-experiment-1-beginner--desktop-gui-4d-encoding--chemical-space-exploration) |
| **Exp 2 · QSAR** | Desktop GUI Tab 2 | Train `ZAORegressor` / `ZAOClassifier` (SVM + LightGBM) & predict new molecules | [Sec 4: QSAR Modeling](docs/guides/EXPERIMENT_GUIDE.en.md#4-experiment-2-desktop-gui-continuous-property-qsar-modeling--inference) |
| **Exp 3 · Scaffolds** | Desktop GUI Tab 3 | Compare `generic` vs `murcko`, check cluster share & export fixed split CSV | [Sec 5: Scaffold Splitting](docs/guides/EXPERIMENT_GUIDE.en.md#5-experiment-3-scientific-hygiene--desktop-gui-scaffold-splitting--leakage-audit) |
| **Exp 4 · Ablation** | `rigorous_benchmark_ablation.py` | Unseen-scaffold Holdout, imbalanced `roc_auc`, `zao=True` vs `False` ablation | [Sec 6: Holdout & Ablation](docs/guides/EXPERIMENT_GUIDE.en.md#6-experiment-4-publication-grade--cli-unseen-scaffold-holdout--zao-ablation) |
| **Exp 5 · Screening** | `stream_encode_library.py` + `scaffold_hopping_screen.py` | 100k–1M streaming encoding & **4D scaffold-hopping virtual screening** | [Sec 7: Streaming & 4D Screen](docs/guides/EXPERIMENT_GUIDE.en.md#7-experiment-5-drug-discovery--cli--gui-large-library-streaming--4d-scaffold-hopping) |
| **Exp 6 · Python API** | Python API | Zero-leakage linear probes, custom `FeatureUnion` fusion, XGBoost / PyTorch | [Sec 8: Python API & Checklist](docs/guides/EXPERIMENT_GUIDE.en.md#8-experiment-6-advanced--python-api-linear-probes-multimodal-fusion--paper-checklist) |

---

## Capabilities, Boundaries & Limitations

### 1. ZAO Model Physical & Scope Boundaries
- **Strict Chemical Domain Filters** (ineligible molecules return `NaN`):
  | Constraint | Allowed Range | Notes |
  | :--- | :--- | :--- |
  | **Molecular Weight** | `100 < MW < 1,000 Da` | Strictly open interval; small fragments, macrocyclic peptides, and large PROTACs are skipped |
  | **Atom Count** | `≤ 100` (incl. explicit H) | Molecules exceeding 100 atoms cannot be embedded |
  | **Force Field** | **MMFF94** parameters required | Organometallics, certain boronates, or exotic elements without MMFF94 params return `NaN` |
  | **Conformer Energy** | `[-300, 3000] kcal/mol` | Molecules with failed embedding or out-of-range MMFF94 energies are rejected |
  | **Standardization** | Parent fragment + neutralization | Different salt forms map to the same canonical molecule |
- **Model Positioning**: ZAO is a **frozen small-molecule 4D representation foundation model**. It does **not** take 3D protein pockets (not a docking/co-folding model), does **not** generate molecules, and is not designed for end-to-end fine-tuning.
- **Non-Bitwise Reproducibility on GPU**: `nvMolKit` GPU conformer generation is not bit-for-bit deterministic across runs. Always embed once and reuse `.npy` files when benchmarking downstream models.
- **License**: `syntheticgestalt/zao` is released under **SG-TVAR-1.0** (internal technical verification & academic research only; no redistribution or commercial production without a commercial license).

### 2. Desktop Workbench (v0.4) Scope vs. Full-Power Python Workflows
> **Important**: The workbench preserves **100% of ZAO's representation accuracy**—it loads the full 223M-parameter FP32 checkpoint and uses the official WSL2 `nvMolKit` GPU conformer pipeline (using `batch_size=16` only bounds VRAM and has zero accuracy loss). For specialized large-scale research workflows, note these 5 UI boundaries:

| Dimension | Desktop Workbench (v0.4) | Native Python / `examples/` Recipes |
| :--- | :--- | :--- |
| **Library Scale** | Browser textarea/upload for **tens to a few thousand** molecules | Constant-memory `ZAOTransformer.stream()` for **100k–1M+ molecules** |
| **Metrics & Probabilities** | Default `scoring`, class labels only | Custom `scoring="roc_auc"` / `"average_precision"` for imbalanced bioassays + `predict_proba` ranking |
| **Rigorous Generalization** | Parity Plot shows in-sample fit (check CV scores for generalization) | Unseen-scaffold **Holdout test evaluation** ($R^2$/RMSE/Spearman/ROC-AUC) + `zao=True` vs `zao=False` **ablation** |
| **Tuning Controls & Cache** | Core hyperparameters only | `timeout`, `random_state`, and disk `cache_dir` for reusing conformers & Mordred descriptors |
| **Advanced Downstream** | Built-in `SVM + LightGBM` voting; since v0.4, cosine similarity search, k-means clustering and MaxMin picking (≤ 200k rows per library, clustering samples 4,000 by default), but no ECFP-contrasted scaffold-hopping screen | **4D Scaffold-Hopping Virtual Screening**, custom time/assay `groups`, and multimodal feature concatenation |

### 3. Hardware & Precision Configuration

| Hardware | Recommended Route | Safe Defaults |
| :--- | :--- | :--- |
| **RTX 2080 8GB (Turing, CC 7.5) + 16GB RAM** | Windows for small sets; WSL2 `nvMolKit` for ≥1k molecules | `batch_size=16`, `chunk_size=200` (WSL2) / `500` (Win), `n_jobs=4` (FP32) |
| **RTX 3090 / 4090 / A100 / H100 (CC ≥ 8.0, 24GB+)** | WSL2 / Linux native `zao[gpu]` | Native `bfloat16` enabled automatically; `batch_size=128–256`, `chunk_size=2000–10000` |

---

## Full-Power Recipes (`examples/`)

0. **Preflight Dataset Audit & Salt-Form Deduplication (`examples/preflight_check.py`)**:
   ```powershell
   .\.venv\Scripts\python.exe examples\preflight_check.py `
     --input examples\data\esol_demo_24.csv --smiles-col smiles --target-col logS
   ```

1. **Constant-Memory Streaming Encoding for 100k–1M Libraries**:
   ```bash
   ~/zao-workspace/.venv/bin/python examples/stream_encode_library.py \
     --input /mnt/c/path/to/library.smi \
     --output-prefix /mnt/c/path/to/library_zao \
     --backend gpu --batch-size 16 --chunk-size 200 --n-jobs 4
   ```
   *(See [examples/stream_encode_library.py](examples/stream_encode_library.py).)*

2. **Rigorous Unseen-Scaffold Benchmark & Ablation (`zao=True` vs `zao=False`)**:
   ```powershell
   # Try right away with the 30-drug BBB demo (use >=200 compounds and --n-trials 50..100 for real benchmarks)
   .\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
     --csv examples\data\cns_bbb_demo_30.csv --smiles-col smiles --target-col bbb_class `
     --task classification --scoring roc_auc --n-trials 5 --cv 5 `
     --ablation --cache-dir .zao_cache `
     --batch-size 16 --n-jobs 4 --save-model models\bbb_ablation.joblib --save-preds outputs\bbb_holdout_preds.csv
   ```
   *(See [examples/rigorous_benchmark_ablation.py](examples/rigorous_benchmark_ablation.py).)*

3. **4D Scaffold-Hopping Virtual Screening (Hit Expansion)**:
   ```powershell
   .\.venv\Scripts\python.exe examples\scaffold_hopping_screen.py `
     --query "CC(=O)Oc1ccccc1C(=O)O" `
     --library-npy library_zao.npy --library-index library_zao_index.csv `
     --top-k 20 --output-csv outputs\scaffold_hopping_hits.csv
   ```
   *(See [examples/scaffold_hopping_screen.py](examples/scaffold_hopping_screen.py).)*

4. **Multimodal Feature Concatenation**:
   ```python
   import numpy as np
   from zao import ZAOTransformer

   zao = ZAOTransformer(device="cuda", batch_size=16, chunk_size=200, n_jobs=4)
   X_zao = zao.transform(smiles_list)            # (N, 2048)
   X_multi = np.hstack([X_zao, X_protein_assay]) # Feed into XGBoost / CatBoost / PyTorch MLP
   ```

---

## Quick Installation & Usage

### 1. Accept Hugging Face Weights License
Accept `SG-TVAR-1.0` on [syntheticgestalt/zao](https://huggingface.co/syntheticgestalt/zao), then authenticate locally:
```powershell
hf auth login
```

### 2. Windows Native Environment (Required)
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=cu128 torch zao
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 3. WSL2 Full-GPU Backend (Optional, Recommended for Large Libraries)
```bash
mkdir -p ~/zao-workspace
uv venv --python 3.12 ~/zao-workspace/.venv
uv pip install --python ~/zao-workspace/.venv/bin/python --torch-backend=cu128 torch "zao[gpu]"
```

### 4. Create Desktop Shortcut & Launch
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1
```
Double-click **`ZAO 分子工作台`** on your Desktop, or launch directly:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

---

## macOS Installation & Launch

ZAO Molecular Workbench also runs on **macOS** (Apple Silicon or Intel). WSL2 and `nvMolKit` are Windows-only components, so there is no "full-GPU engine" option on macOS — the top bar automatically hides/disables the WSL2 button and always uses the **native engine**: on Apple Silicon, PyTorch automatically uses **MPS** (Metal) acceleration; on Intel Macs it falls back to CPU inference. RDKit conformer generation is CPU-multithreaded on every platform and is unaffected.

### 1. Install the Python Environment (Required)
Recommended via [`uv`](https://docs.astral.sh/uv/) (Python 3.12):
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python3 torch zao
uv pip install --python .venv/bin/python3 -r requirements.txt
```

On an **exFAT external drive**, macOS can create AppleDouble metadata files such as `._numba`, causing `uv pip install` to fail wheel `RECORD` validation. Install dependencies with `pip` in a fresh virtual environment or move the project to an APFS volume. [uv #18790](https://github.com/astral-sh/uv/issues/18790)

```bash
.venv/bin/python3 -m ensurepip
.venv/bin/python3 -m pip install --no-compile torch -r requirements.txt
```

### 2. Create Desktop Shortcut & Launch
```bash
bash scripts/create_shortcut_mac.sh
```
This creates **`ZAO 分子工作台.command`** on your Desktop — double-click it to launch the standalone app window (if macOS blocks it on first run, allow it under System Settings → Privacy & Security). You can also launch directly for debugging:
```bash
.venv/bin/python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```
or run the cross-platform launcher directly (the macOS equivalent of Windows' `launch_zao_ui.pyw`):
```bash
.venv/bin/python3 launch_zao_ui_mac.py
```

---

## Development Self-Check & CI

After installing the dependencies, run the cross-platform smoke test to confirm that ZAO can encode three molecules into 2,048-dimensional embeddings on your machine:

```bash
python smoke_test.py                 # auto-detect: CUDA -> Apple MPS -> CPU
python smoke_test.py --device cpu    # force a specific device
```

It prints the PyTorch / ZAO versions, the device actually used, encoding time and L2 norms, and asserts a `(3, 2048)` output with no NaN / Inf. CUDA is not required on macOS: Apple Silicon uses MPS and Intel Macs fall back to CPU. A missing Windows-only `nvMolKit` backend is reported but never fails the check.

The repository also ships dependency-free unit tests and a lightweight CI workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). Every push / PR runs the compile, unit-test, doc-link and doctor gates on **Ubuntu + Windows** — no torch, ZAO, RDKit or model weights needed. Because GitHub's hosted macOS arm64 pool is capacity-constrained, Apple Silicon coverage moved to [`.github/workflows/macos-arm64.yml`](.github/workflows/macos-arm64.yml), a **weekly scheduled + manually triggered** workflow running the same gates:

```bash
python -m unittest discover -s tests -v
```

The theory tab has its own structural tests ([`tests/test_theory_panel.py`](tests/test_theory_panel.py)): Node (preinstalled on the Ubuntu / Windows runners) loads `theory.js`, parses every MathML block, and checks tag structure, badge kinds, anchors, jump buttons and that every function cited under "source location" really exists. They skip themselves when `node` is not installed instead of failing.

The **real encoding smoke test** (torch + zao + HF weights) lives in the `real-smoke` job of the same arm64 workflow: it installs the dependencies, downloads the ~890 MB `syntheticgestalt/zao` checkpoint and runs `python smoke_test.py --device auto` (MPS on Apple Silicon). It needs the repository secret `HF_TOKEN` from an account that accepted the `SG-TVAR-1.0` licence on Hugging Face. **If the secret is absent the job prints an explicit skip notice instead of failing CI.** The checkpoint is cached after the first download, and manual runs can force `mps` or `cpu` via the `device` input.

---

## Documentation & Project Resources

| I want to… | Go here |
| --- | --- |
| Run the six standard experiment workflows | [Experiment Guide (中文)](docs/guides/EXPERIMENT_GUIDE.md) · [English Guide](docs/guides/EXPERIMENT_GUIDE.en.md) |
| Integrate EGMOF inverse design with ZAO linker screening | [EGMOF Integration Guide (中文)](docs/guides/EGMOF_INTEGRATION.md) |
| Call the backend from Python / check fields | [API Reference](docs/API_REFERENCE.md) |
| Fix an error by symptom | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Modify code or add an endpoint | [Development Guide](docs/DEVELOPMENT.md) · [Contributing](CONTRIBUTING.md) |
| Run the advanced CLI scripts | [examples/ README](examples/README.md) |
| See what changed | [Changelog](CHANGELOG.md) |
| Explore the interactive 2D / 3D architecture | [docs/architecture/](docs/architecture/) |
| Look up the math behind each step | In-app **Theory & Formulas** tab · [THEORY.md](docs/THEORY.md) (Chinese text, English summary) |
| Cite this project | [CITATION.cff](CITATION.cff) |

Broken links or docs that disagree with the code are worth reporting via the [issue template](.github/ISSUE_TEMPLATE/bug_report.md); CI validates every relative Markdown link automatically.

---

## License & Attribution

- The workbench UI, FastAPI backend, launcher, and example scripts in this repository are licensed under the **MIT License** ([LICENSE](LICENSE)).
- This repository **does not** distribute the `zao` package or pretrained weights; [`syntheticgestalt/zao`](https://huggingface.co/syntheticgestalt/zao) remains the property of SyntheticGestalt and is governed by the **SG-TVAR-1.0** license.
