# 后端 API 速查 · API Reference

工作台前端由 FastAPI 托管在 `http://127.0.0.1:8765/`，本文列出后端全部 **24 个端点**（其中 7 个属于 EGMOF 集成）、请求模型字段与异步任务轮询方式。交互式文档（Swagger UI）在 `/docs`，机器可读 schema 在 `/openapi.json`。

> 配套阅读：[DEVELOPMENT.md](DEVELOPMENT.md)（目录地图与新增端点流程）、[TROUBLESHOOTING.md](TROUBLESHOOTING.md)（报错排查）。

---

## 1. 端点总览

| 方法 | 路径 | 作用 | 返回 |
| --- | --- | --- | --- |
| `GET` | `/` | 返回 `app/static/index.html` 单页界面 | `text/html` |
| `GET` | `/favicon.ico` | 应用图标 | `image/x-icon` |
| `GET` | `/api/health` | 存活探针 | `{status: "ok", pid}` |
| `GET` | `/api/system` | 平台 / GPU / 内存 / 引擎 / 文件列表总览 | 见 §3 |
| `GET` | `/api/system/telemetry` | 轻量实时遥测（仅 GPU / 内存 / 模型加载状态，不做目录扫描） | `{gpu, ram, windows: {model_loaded}}` |
| `GET` | `/api/presets` | 内置示例分子、24 分子 ESOL 数据、骨架示例 | `{encode_presets, train_demo_esol, scaffold_preset}` |
| `POST` | `/api/inspect` | 校验 SMILES 并渲染 2D 结构 SVG | 最多 36 个分子的检查结果 |
| `POST` | `/api/parse-csv` | 解析上传的 `.csv` / `.smi` | 列信息、行数据与目标列的 `target_profiles` |
| `POST` | `/api/preflight` | 审计训练数据的化学域、骨架与目标分布 | 合格率、重复母核、标签冲突、推荐折数等 |
| `POST` | `/api/encode` | 启动 4D 编码任务 | `{job_id}` |
| `POST` | `/api/train` | 启动建模 / 调参任务 | `{job_id}` |
| `POST` | `/api/predict` | 启动新分子预测任务 | `{job_id}` |
| `GET` | `/api/jobs/{job_id}` | 查询异步任务状态与结果 | 任务对象 |
| `POST` | `/api/jobs/{job_id}/cancel` | 请求取消排队中或运行中的任务 | `{ok, status}` |
| `POST` | `/api/scaffold` | 骨架划分与防泄漏检查（同步） | 骨架统计 + 划分 CSV |
| `GET` | `/api/download/{folder}/{filename}` | 下载 `outputs/` 或 `models/` 中的文件 | 文件流 |
| `POST` | `/api/open-folder` | 在系统文件管理器打开目录 | `{ok, path}` |
| `POST` | `/api/unload` | 卸载本机模型并清理显存 | `{ok, was_loaded, gpu}` |
| `POST` | `/api/shutdown` | 关闭后端服务进程 | `{ok: true}` |
| `GET` | `/api/libraries` | 列出 `outputs/` 中的表征库（`.npy` + 同名 `.csv`），含分子数、维度与是否可用 | `{libraries, usable_count, outputs_dir}` |
| `GET` | `/api/libraries/{stem}/molecules` | 分页 / 筛选获取某个库的分子名称（`?q=&offset=0&limit=200&include_smiles=false`），标记编码失败的行 | `{library, molecules, total, filtered_total, offset, limit, has_more}` |
| `POST` | `/api/search` | 余弦相似度检索（库内分子或新 SMILES 作查询） | `{job_id}` |
| `POST` | `/api/cluster` | k-means++ 聚类 + MaxMin 多样性挑选 | `{job_id}` |
| `GET` | `/api/queue` | 当前占用模型的任务与排队情况 | `{running, queued, total}` |
| `GET` | `/api/history` | 运行历史（`?limit=&kind=&status=`）与统计 | `{records, stats}` |
| `GET` | `/api/history/{job_id}` | 单条历史记录 | 记录对象；不存在时 404 |
| `DELETE` | `/api/history/{job_id}` | 删除一条历史记录（不删除输出文件） | `{ok}` |
| `POST` | `/api/history/clear` | 清空历史记录（不删除输出文件） | `{ok, removed}` |
| `GET` | `/api/egmof/status` | 探测 `egmof-rs`、ONNX 模型目录与隔离 CIF 环境 | 环境对象 |
| `POST` | `/api/egmof/config` | 校验并保存 EGMOF 路径到 `egmof_config.json` | 环境对象；路径不存在 / 不可执行时 400 |
| `GET` | `/api/egmof/demo` | 12 条 H₂ 储氢示例 MOF | `{mofs}` |
| `POST` | `/api/egmof/parse-mof-csv` | 解析上传的 `egmof-rs` 输出 CSV / 纯文本 | `{row_count, mofs}` |
| `POST` | `/api/egmof/extract-linkers` | 拆解、封端、去重并校验有机配体（同步） | 提取结果 + 可选配体 CSV |
| `POST` | `/api/egmof/generate` | 启动 `egmof-rs` 条件生成任务 | `{job_id}` |
| `POST` | `/api/egmof/build-cif` | 在隔离 EGMOF Python 环境中组装 `.cif` | `{job_id}` |

> 命名提醒：`engine="windows"` 在代码里表示**本机引擎**（Windows CUDA / macOS MPS / Linux CPU），并非只限 Windows；`engine="wsl2"` 才是 Windows 专属的全 GPU 引擎。非 Windows 平台传 `wsl2` 会返回 400。

---

## 2. 请求模型（Pydantic）

所有 `POST` 的 JSON 请求体字段如下；越界值由 `Field(...)` 直接返回 422。

### `InspectRequest` — `/api/inspect`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `smiles` | `list[str]` | 必填 | SMILES 列表 |
| `names` | `list[str] \| null` | `null` | 名称列表，缺省为 `Mol_1 ...` |

### `EncodeRequest` — `/api/encode`

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `engine` | `str` | `"windows"` | `windows` / `wsl2` |
| `smiles` | `list[str]` | 必填 | 至少一个 |
| `names` | `list[str] \| null` | `null` | 长度不符时自动重建 |
| `num_conformers` | `int` | `10` | `1–50` |
| `batch_size` | `int` | `16` | `1–128` |
| `chunk_size` | `int` | `200` | `10–5000` |
| `n_jobs` | `int` | `4` | `1–16` |
| `save_prefix` | `str` | `"zao_embeddings"` | 经 `safe_filename()` 净化 |

### `TrainRequest` — `/api/train`

在 `EncodeRequest` 的基础上增加：

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `y` | `list[Any]` | 必填 | 回归值或分类标签 |
| `task_type` | `str` | `"regression"` | `regression` / `classification` |
| `model_name` | `str` | `"zao_model"` | 保存到 `models/` |
| `n_trials` | `int` | `10` | `5–200`，Optuna 试验次数 |
| `cv` | `int` | `5` | `2–10`，内折数 |
| `scoring` | `str \| null` | `null` | 自定义评分指标，`auto` 使用引擎默认值 |
| `search_blocks` | `bool` | `true` | 搜索特征块组合 |
| `use_zao` | `bool` | `true` | 是否拼接 ZAO 表征 |
| `use_mordred` | `bool` | `false` | 是否加入 Mordred 描述符 |

### `PredictRequest` — `/api/predict`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `model_name` | `str` | 必填 | `models/` 中已保存的模型 |
| `smiles` | `list[str]` | 必填 | 待预测分子 |
| `names` | `list[str] \| null` | `null` | 可选名称 |

### `ScaffoldRequest` — `/api/scaffold`

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `smiles` | `list[str]` | 必填 | 至少一个 |
| `names` | `list[str] \| null` | `null` | 可选名称 |
| `scaffold_type` | `str` | `"generic"` | `generic` / `murcko` |
| `split_mode` | `str` | `"kfold"` | `kfold` / `shuffle` |
| `n_splits` | `int` | `5` | `2–20` |
| `test_size` | `float` | `0.2` | `0.05–0.95`（开区间） |

### EGMOF 请求模型

`EgmofConfigRequest` — `/api/egmof/config`：`egmof_rs_bin`、`models_dir`、`egmof_repo_dir`、`egmof_python_bin` 四个字符串，空串表示自动探测。非空的可执行文件必须存在（或能在 `PATH` 中找到），POSIX 上还须有执行权限；目录必须存在。

`EgmofGenerateRequest` — `/api/egmof/generate`：

| 字段 | 类型 | 默认 | 约束 |
| --- | --- | --- | --- |
| `target` | `float` | `25.0` | 目标性质值 |
| `num_samples` | `int` | `64` | `1–2048` |
| `sampler` | `str` | `"ddim"` | `ddim` / `ddpm` |
| `steps` | `int` | `50` | `1–1000` |
| `topk` | `int` | `5` | `1–20`，beam 宽度 |
| `temperature` | `float` | `1.0` | `(0, 5]` |
| `max_len` | `int` | `64` | `8–256` |
| `wmse_target` | `float` | `0.5` | `(0, 50]` |
| `device` | `str` | `"auto"` | `auto` / `cpu` / `dml`（非 Windows 上 `dml` 回退 CPU） |
| `seed` | `int` | `42` | |
| `capping_mode` | `str` | `"auto"` | `auto` / `h` / `cooh` / `ch3` |
| `deduplicate` | `bool` | `true` | 按封端后 SMILES 去重 |
| `timeout_sec` | `int` | `1800` | `30–86400`，超时后强制终止整个子进程树 |

`EgmofExtractRequest` — `/api/egmof/extract-linkers`：`mofs`（字符串或 `{filename, wmse, pred_value}`，最多 5000 条）、`capping_mode`、`deduplicate`、`save_csv`。返回的每个配体字段见 [EGMOF 集成指南](guides/EGMOF_INTEGRATION.md)。

`EgmofBuildCifRequest` — `/api/egmof/build-cif`：`mof_names`（最多 500 条，每条不超过 4096 个字符）、`opt_engine`（`mmff` / `uff` / `xtb`）、`timeout_sec`（同上）。

输出文件名形如 `egmof_mofs_<时间戳>_<job_id>.csv`，同一秒内的多个请求不会互相覆盖。

### `SearchRequest` — `/api/search`

| 字段 | 类型 | 默认 | 约束 / 说明 |
| --- | --- | --- | --- |
| `library` | `str` | 必填 | 表征库名（`.npy` 的文件名去掉扩展名）；含 `/`、`\`、`..` 时 400 |
| `query_smiles` | `str \| None` | `None` | 新分子查询：先用本机引擎编码（进入任务队列） |
| `query_index` | `int \| None` | `None` | 库内查询：库 CSV 中的行号（0 起）；与 `query_smiles` 至少给一个 |
| `top_k` | `int` | `20` | `1–200` |
| `min_score` | `float` | `-1.0` | `-1–1`，低于此余弦相似度的命中被截断 |
| `exclude_self` | `bool` | `True` | 库内查询时排除查询分子自身 |
| `render_svg` | `bool` | `True` | 是否为每条命中渲染 2D 结构 |
| `num_conformers` / `batch_size` / `n_jobs` | `int` | `10` / `16` / `4` | 仅在编码新查询分子时使用 |
| `save_csv` | `bool` | `True` | 写出 `outputs/search_<库>_<时间>.csv` |

结果：`{library, library_size, query_label, query_svg, query_is_new, returned, top_score, hits: [{rank, index, name, smiles, score, svg}], output_csv_name}`。

### `ClusterRequest` — `/api/cluster`

| 字段 | 类型 | 默认 | 约束 / 说明 |
| --- | --- | --- | --- |
| `library` | `str` | 必填 | 同上 |
| `k` | `int` | `6` | `2–50`；可用分子少于 `k` 时 400 |
| `seed` | `int` | `0` | `0–10000`，k-means++ 播种与抽样 |
| `n_init` | `int` | `4` | `1–20`，重启次数，取惯性最小者 |
| `pick_count` | `int` | `12` | `1–500`，MaxMin 挑选数 |
| `max_molecules` | `int` | `4000` | `10–50000`，超过则按种子随机抽样 |
| `render_svg` / `save_csv` | `bool` | `True` | 同上；挑选集只为前 24 个渲染结构 |

结果：`{n_molecules, library_size, k, inertia, silhouette, clusters: [{id, size, share, mean_similarity, representative}], picked: [{…, cluster}], n_picked, pick_spread: {min_distance, mean_distance}, pca: {points: [{x, y, c, name}], explained_ratio}, output_csv_name}`。`silhouette` 在分子数 > 1,500 或簇数不足时为 `null`。

### `OpenFolderRequest` — `/api/open-folder`

| 字段 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `folder` | `str` | `"outputs"` | `outputs` / `models`，其他值回退到仓库根目录 |

---

## 3. `/api/system` 返回结构

```jsonc
{
  "platform": "Windows",              // Windows / Darwin / Linux
  "gpu": { /* nvidia-smi 解析结果；macOS 走 {"available": false, "apple_mps": true} */ },
  "ram": { /* 平台相关的可用内存信息 */ },
  "hardware_profile": { /* tier、engine、batch_size、chunk_size、n_jobs 等推荐值 */ },
  "windows": {
    "torch": "2.x", "cuda": "12.8", "cuda_available": true,
    "zao": "0.1.x", "model_loaded": false, "weights_cached": true
  },
  "wsl2": { "available": false, "error": "WSL2 仅支持 Windows 系统" },
  "outputs": [ /* outputs/ 最近 25 个文件 */ ],
  "models":  [ /* models/ 中已保存的模型 */ ]
}
```

查询参数 `?refresh_wsl=true` 可强制重新探测 WSL2（默认使用缓存，避免每次轮询都启动 `wsl.exe`）。

---

### 训练数据预检

`POST /api/preflight` 接收 JSON。传入 `smiles` 数组以及可选的 `names`、`y` 和 `max_rows`。默认最多抽样 500 行，`max_rows` 可设为 20–2000。返回 `sampled`、`evaluated_rows`、`pass_rate`、`target_conflicts`、`generic_scaffolds` 和 `recommended_cv` 等字段。提供 `y` 时还返回 `target_profile`。

## 4. 异步任务模型

`/api/encode`、`/api/train`、`/api/predict`、`/api/search`、`/api/cluster`、`/api/egmof/generate` 和 `/api/egmof/build-cif` 立即返回 `{"job_id": "..."}`，实际计算在后台线程执行。前端轮询 `/api/jobs/{job_id}`：

```jsonc
{
  "job_id": "a1b2c3d4e5",
  "kind": "encode",              // encode / train / predict / search / cluster / egmof_generate / egmof_cif
  "status": "queued",            // queued / running / cancelling / done / error / cancelled
  "queue_position": 1,           // 1 表示排在第一位，0 表示不在等待队列
  "cancellable": true,
  "progress": {"phase": "queued", "current": 0, "total": 0, "percent": 0.0},
  "logs": ["[12:00:01] ..."],    // 增量日志
  "result": null,                // done 时为结果对象
  "error": null                  // error 时为异常文本
}
```

轮询示例（PowerShell / bash 通用）：

```bash
curl -s -X POST http://127.0.0.1:8765/api/encode \
  -H "Content-Type: application/json" \
  -d '{"smiles":["CC(=O)Oc1ccccc1C(=O)O","c1ccc2[nH]ccc2c1"],"num_conformers":10}'

curl -s http://127.0.0.1:8765/api/jobs/<job_id>
```

建议轮询间隔 0.5–1 s；`status` 为 `done` / `error` / `cancelled` 时停止。

取消时调用 `POST /api/jobs/{job_id}/cancel`。排队任务立即移出队列并进入 `cancelled`。运行中任务先进入 `cancelling`，在下一处安全检查点停止，EGMOF 和 WSL2 子进程任务会终止子进程树。对同一任务重复取消或取消已结束任务会返回当前状态。队列条目同时返回 `job_status`、`queue_position`、`cancellable` 和 `progress`。

`GET /api/history` 返回的记录可包含 `replay`。旧记录可能没有该字段。大批数据会裁剪内联内容，有可用 CSV 时可从 `source_csv` 恢复。

### 本机访问限制

所有路由都经过 `app/local_guard.py`：

- `Host` 必须是 `127.0.0.1` / `localhost` / `::1`，防御 DNS rebinding；
- `POST` / `PUT` / `PATCH` / `DELETE` 如果带有非本机的 `Origin`（或 `Sec-Fetch-Site: cross-site`），一律拒绝，防御 CSRF。

被拒绝的请求返回 403 与 JSON `detail`。`curl` 等不带 `Origin` 的本地脚本不受影响。如确需从局域网访问（例如自行用 `--host 0.0.0.0` 启动），用 `ZAO_ALLOWED_HOSTS=192.168.1.20,mybox.local` 放行额外主机名。

> WSL2 引擎的任务由 `app/wsl_worker.py` 在 WSL2 Ubuntu 的虚拟环境中执行，请求与结果通过 `jobs/` 下的 JSON 文件交换；切换引擎前会先调用 `unload_windows_model()` 释放本机显存。

---

## 5. 上传与下载细节

- `/api/parse-csv` 为 `multipart/form-data`，字段名 `file`；以 `utf-8-sig` 解码（容忍 BOM）。
- `.smi` 文件逐行解析：忽略空行与 `#` 注释，第一列为 SMILES，第二列可选为名称。
- `.csv` 自动识别 `smiles` / `smi` / `canonical_smiles` / `mol` 列；找不到时退回第一列，其余列作为候选目标列返回。
- `/api/download/{folder}/{filename}` 仅允许 `outputs`、`models` 两个目录，并校验解析后的路径仍在目录内，防止路径穿越。

---

## 6. 错误码

| 状态码 | 典型场景 |
| --- | --- |
| `400` | SMILES 为空、`engine` 非法、非 Windows 传 `wsl2`、独特骨架数少于折数、非法下载目录 |
| `404` | `job_id` 不存在、下载文件不存在 |
| `422` | 请求体字段类型错误或越界（Pydantic 自动校验） |
| `500` | 后台任务内部异常；同时该任务的 `status` 会被置为 `error` 并写入 `error` 文本 |

后台任务的异常不会让 HTTP 请求失败——务必检查轮询结果里的 `status` 与 `error`。

---

## 7. 安全边界

- 启动器与文档都把服务绑定到 **`127.0.0.1`**，本项目**没有身份认证、没有 CSRF 防护**。
- `/api/shutdown` 会直接结束进程；`/api/open-folder` 会调用系统文件管理器；`/api/unload` 会释放 GPU 资源。这些端点只应被本机前端调用。
- **不要把 `--host 0.0.0.0` 用于公网或不可信局域网**，也不要用反向代理把该服务暴露出去。
- 所有输出落在仓库内 `outputs/`、`models/`、`jobs/`、`logs/`，均已被 `.gitignore` 忽略。
