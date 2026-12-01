# 后端 API 速查 · API Reference

工作台前端由 FastAPI 托管在 `http://127.0.0.1:8765/`，本文列出后端全部 **16 个端点**、请求模型字段与异步任务轮询方式。交互式文档（Swagger UI）在 `/docs`，机器可读 schema 在 `/openapi.json`。

> 配套阅读：[DEVELOPMENT.md](DEVELOPMENT.md)（目录地图与新增端点流程）、[TROUBLESHOOTING.md](TROUBLESHOOTING.md)（报错排查）。

---

## 1. 端点总览

| 方法 | 路径 | 作用 | 返回 |
| --- | --- | --- | --- |
| `GET` | `/` | 返回 `app/static/index.html` 单页界面 | `text/html` |
| `GET` | `/favicon.ico` | 应用图标 | `image/x-icon` |
| `GET` | `/api/health` | 存活探针 | `{status: "ok", pid}` |
| `GET` | `/api/system` | 平台 / GPU / 内存 / 引擎 / 文件列表总览 | 见 §3 |
| `GET` | `/api/presets` | 内置示例分子、24 分子 ESOL 数据、骨架示例 | `{encode_presets, train_demo_esol, scaffold_preset}` |
| `POST` | `/api/inspect` | 校验 SMILES 并渲染 2D 结构 SVG | 最多 36 个分子的检查结果 |
| `POST` | `/api/parse-csv` | 解析上传的 `.csv` / `.smi` | 列信息 + 行数据 |
| `POST` | `/api/encode` | 启动 4D 编码任务 | `{job_id}` |
| `POST` | `/api/train` | 启动建模 / 调参任务 | `{job_id}` |
| `POST` | `/api/predict` | 启动新分子预测任务 | `{job_id}` |
| `GET` | `/api/jobs/{job_id}` | 查询异步任务状态与结果 | 任务对象 |
| `POST` | `/api/scaffold` | 骨架划分与防泄漏检查（同步） | 骨架统计 + 划分 CSV |
| `GET` | `/api/download/{folder}/{filename}` | 下载 `outputs/` 或 `models/` 中的文件 | 文件流 |
| `POST` | `/api/open-folder` | 在系统文件管理器打开目录 | `{ok, path}` |
| `POST` | `/api/unload` | 卸载本机模型并清理显存 | `{ok, was_loaded, gpu}` |
| `POST` | `/api/shutdown` | 关闭后端服务进程 | `{ok: true}` |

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
| `scoring` | `str \| null` | `null` | 自定义评分指标 |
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

## 4. 异步任务模型

`/api/encode`、`/api/train`、`/api/predict` 立即返回 `{"job_id": "..."}`，实际计算在后台线程执行。前端轮询 `/api/jobs/{job_id}`：

```jsonc
{
  "job_id": "a1b2c3d4e5",
  "kind": "encode",              // encode / train / predict
  "status": "queued",            // queued -> running -> done | error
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

建议轮询间隔 0.5–1 s；`status` 为 `done` / `error` 时停止。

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
