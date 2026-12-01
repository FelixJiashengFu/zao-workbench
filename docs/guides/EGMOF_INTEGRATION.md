# EGMOF 联合集成与有机配体筛选指南

本指南说明如何在 **ZAO 分子工作台 (`zao-workbench`)** 中，与独立的 [**EGMOF**](https://github.com/FelixJiashengFu/EGMOF) 仓库实现**双方向融合**：

1. **方向 1（工程解耦集成）**：保持 `zao-workbench` 与 `EGMOF` 两个 Git 仓库各自独立维护与更新，在桌面工作台新增 **「MOF 逆向生成」** 标签页，通过子进程调用零 Python 运行时依赖的 Rust ONNX 引擎 `egmof-rs`（并在启动前自动释放 ZAO 驻留的 GPU/MPS 显存）。如需进一步组装 3D `.cif` 晶体，可选在隔离的 EGMOF Python 环境中通过子进程调用 `PORMAKE`，彻底避免 `numpy<2` / `pormake` / `molSimplify` 与 ZAO 主环境的依赖冲突。
2. **方向 2（科研工作流串联）**：自动解析 `egmof-rs` 生成的 MOF 序列（`topo+node+edge`），拆解出其中的**已知有机配体**（内置 `app/data/egmof_organic_bbs.json` 目录，涵盖 248 个有机构筑单元与 554 个金属节点/边标记）以及**全新生成的 SELFIES 有机配体**，对 `[Lr]` 连接位点执行化学合理的封端转换后，直接送入 ZAO 工作台进行 4D 构象 PCA 探索、余弦相似度分析、性质预测 (`ZAORegressor` / `ZAOClassifier`) 与 Murcko 骨架去重。

---

## 1. 系统架构与文件边界

```text
EGMOF 仓库 (独立维护 / 保留上游 Fork)
  ├── scripts/export_onnx.py      ──▶ 导出 ONNX 模型 + metadata.json (含 bb2selfies)
  └── egmof-rs/                   ──▶ 纯 Rust ONNX 推理二进制 (Windows DirectML / macOS & Linux CPU)
         │ (子进程调用 + 自动卸载 ZAO GPU 显存)
         ▼
ZAO 分子工作台 (zao-workbench)
  ├── app/data/egmof_organic_bbs.json  (248 个 EGMOF 有机配体 + 554 个金属节点/边目录)
  ├── app/egmof_bridge.py              (路径探测、CLI 调度、SELFIES 解码、[Lr] 封端、隔离 CIF 组装)
  ├── app/server.py                    (/api/egmof/* 端点，调用 inspect_single_molecule 做 ZAO 域校验)
  └── Tab 4「MOF 逆向生成」 ──(一键送入)──▶ Tab 1 4D 编码 / Tab 2 QSAR 预测 / Tab 3 骨架划分
```

---

## 2. 环境准备与自动探测

工作台默认按以下优先级自动探测 `egmof-rs` 与模型目录，也可在 **「MOF 逆向生成」** 面板顶部的折叠设置中手动指定并保存到 `egmof_config.json`（已加入 `.gitignore`）：

1. 本地配置文件 `egmof_config.json`
2. 环境变量：`EGMOF_RS_BIN`、`EGMOF_MODELS_DIR`、`EGMOF_REPO_DIR`、`EGMOF_PYTHON_BIN`
3. 同级或默认工作目录自动探测（如 `../EGMOF`、`~/.gemini/antigravity/scratch/EGMOF`、`~/EGMOF`）

### 2.1 编译 `egmof-rs`

在 `EGMOF/egmof-rs/` 目录下执行：

```bash
cargo test --release
cargo build --release
```

- **Windows**：自动启用 DirectML GPU (`--device dml` / `--device auto`) 并支持自动回退 CPU。
- **macOS / Linux**：仅编译 CPU Provider；`--device auto` 默认走 CPU，`--device dml` 会打印一次提示后自动回退 CPU。

### 2.2 导出 ONNX 模型（仅当需要现场跑 `egmof-rs` 推理时）

在 `EGMOF` 仓库的独立虚拟环境中执行：

```bash
python scripts/download_task_ckpt.py
python scripts/export_onnx.py
```

`egmof-rs/models/` 目录中需包含：
- `metadata.json`
- `prop2desc_unet.onnx`
- `desc2mof_encoder.onnx`
- `desc2mof_decoder.onnx`
- `mof2desc_encoder.onnx`
- `rf_model.onnx`（可选，Random Forest 目标性质预测器）

> **无 ONNX 模型也可开箱体验**：即使尚未导出 ONNX 权重，仍可直接点击界面中的 **「载入 H₂ 储氢示例 MOF (12 个)」** 或导入已有 `egmof-rs` 输出 `.csv`，立即体验配体拆解、2D 结构校验与 ZAO 4D 工作流串联。

---

## 3. `[Lr]` 连接位点封端策略

EGMOF 使用虚原子 `[Lr]`（Lawrencium，原子序数 103）标记有机配体与金属簇的连接位点。ZAO 基础模型需要合法的闭合有机小分子作为输入，工作台提供四种封端模式：

| 模式 | 化学规则 | 典型示例 |
| :--- | :--- | :--- |
| `auto`（推荐） | `[Lr]` 连接在 **碳原子 (C)** 上时转换为羧酸 **`-COOH`**；连接在 **杂原子 (N/O/S)** 上时转换为 **`-H`** | `N10` → 均苯三甲酸 (`O=C(O)c1cc(C(=O)O)cc(C(=O)O)c1`)；`E101` → 1,6-己二胺 (`NCCCCCCN`) |
| `cooh` | 全部 `[Lr]` 统一转换为羧酸 `-COOH` | 适合统一作为羧酸类配体对比溶解度 |
| `h` | 全部 `[Lr]` 直接去金属化转为 `-H` | 保留配体核心芳香/脂肪母核 |
| `ch3` | 全部 `[Lr]` 转换为甲基 `-CH3` | 保持连接位点空间位阻估算 |

所有 `248` 个内置有机单元在四类模式下均已验证可通过 RDKit 化学价态校验并输出规范 SMILES（CI 的 `chemistry-tests` job 安装 RDKit + SELFIES 后逐个复核）。

### 3.1 PORMAKE 连接约定与封端置信度

「能通过 RDKit 校验」不等于「就是真实的配体前驱体」。`auto` / `cooh` 中的 `-COOH` 规则依赖 PORMAKE 的组装约定：

- PORMAKE 把每个连接点 `X` 放在离所属原子约**半个键长**（≈0.75 Å）处，组装时节点与配体的两个 `X` 重合、各自删除，于是形成一根完整的键。
- 对**羧酸根金属节点**（如 `N101`，Dy₂(COO)₆），羧酸根的碳与两个氧**属于金属节点**。因此有机单元上连在碳原子上的 `[Lr]`，确实对应一个 `-COOH`。连在酰基碳上的情况（如 `E120`）因此会封成 α-酮酸 / 乙醛酸，这是组装结果的忠实还原，不是 bug。
- 但内置的 534 个金属节点中只有约 297 个是纯羧酸根连接，其余是芳基/卟啉碳（如 `N100` 铁卟啉）、唑环碳（四唑/三唑）、氮原子或多种方式混合。对这些 MOF，`-COOH` 封端只是近似。

为此目录（schema v2）新增 `metal_links` 字段，由 `scripts/build_egmof_bb_catalog.py` 读取 PORMAKE 构筑单元库中每个金属节点/边的 `X` 所属原子，分为 `carboxylate` / `azolate` / `carbon` / `nitrogen` / `metal` / `mixed` / `other` / `unknown`。提取结果中每个配体带有：

| 字段 | 含义 |
| :--- | :--- |
| `cap_confidence = "high"` | 至少一个母体 MOF 只使用羧酸根金属节点，`-COOH` 产物就是它的真实前驱体 |
| `cap_confidence = "low"` | 所有母体 MOF 的金属节点都不是纯羧酸根连接，`cap_note` 写明连接方式 |
| `cap_confidence = "unknown"` | 节点连接方式未知（如旧版目录） |
| `cap_confidence = null` | 未加 `-COOH`（如全部 `-H`），或用户强制选择了 `h` / `ch3` |

界面上显示为「封端可信 / 封端近似 / 节点未知」徽章，导出的配体 CSV 也新增 `cap_confidence` 列。

重建目录（需要 EGMOF 的 `desc2mof/data` 与安装了 `pormake` 的环境，例如 EGMOF 自己的虚拟环境）：

```bash
python scripts/build_egmof_bb_catalog.py --egmof-data-dir ../EGMOF/src/egmof/desc2mof/data
# 或显式指定 PORMAKE 库：--pormake-bbs-dir /path/to/pormake/database/bbs
```

---

## 4. 典型科研工作流（EGMOF → ZAO）

1. **条件逆向生成**：在 **「MOF 逆向生成」** 中设置目标性质（如 H₂ 吸附 `25.0 g/L`）、采样步数 `steps=50`（DDIM）与 `wmse_target=0.5`，运行 `egmof-rs`（系统会先自动卸载驻留的 ZAO 模型以释放显存）。
2. **配体拆解与去重**：使用 `auto` 封端并勾选 **「按 SMILES 去重」**，工作台会汇总每个配体出现的母体 MOF 数量、最优 WMSE 与预测性质，并通过 `inspect_single_molecule` 校验是否满足 ZAO 编码域（`100 < MW < 1000 Da`、含氢原子数 `≤ 100`、MMFF94 力场兼容）。
3. **ZAO 4D 评估与筛选**：
   - 点击 **「送入『分子编码与分析』」**：计算 2,048 维 ZAO 表征、绘制 2D PCA 化学空间分布与余弦相似度矩阵，定量比较全新 SELFIES 配体与已知配体的结构新颖性。
   - 点击 **「送入『性质预测建模』」**：直接用已训练的 `ZAORegressor`（如水溶性 ESOL 模型）筛选更易溶解、便于溶剂热合成的配体。
   - 点击 **「送入『骨架划分工具』」**：提取 Bemis-Murcko 骨架做簇分析与去重。
4. **可选 3D 晶体组装 (`.cif`)**：若配置了独立的 EGMOF Python 环境与仓库路径，可勾选筛选后的 MOF 序列，点击 **「组装选中 MOF (.cif)」**，在隔离的子进程中调用 `make_bb` + `PORMAKE` 生成 `.cif` 并打包为 `.zip` 下载。
