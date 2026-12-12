# 在 AI 客户端中使用本机 ZAO 工作台

`zao-mcp` 基于 [MCP 官方 Rust SDK](https://github.com/modelcontextprotocol/rust-sdk)，通过 [stdio](https://modelcontextprotocol.io/specification/latest/basic/transports) 与客户端通信。默认提供 8 个只读工具。仓库内的 [Codex 技能](../.agents/skills/zao-workbench/SKILL.md) 给出了分子筛选、训练集预检、构象复核和表征检索的操作步骤。普通浏览器工作流无需构建或注册 MCP。

## 1. 构建和连接

先按 [主项目说明](../README.md) 装好工作台的 Python 环境。使用安装了稳定版 Rust 的终端，在仓库根目录运行以下命令，并让本机服务保持运行。

```bash
cargo build --release --locked --manifest-path native/zao-mcp/Cargo.toml
python -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

如果已有服务，直接使用其端口。新开终端回到仓库根目录，按需用 [Codex CLI](https://developers.openai.com/codex/mcp/) 注册。此步骤会修改本机 Codex 配置。若已有同名连接，先用 `codex mcp get zao` 检查。

**macOS / Linux**

```bash
codex mcp add zao --env ZAO_MCP_PORT=8765 -- "$PWD/native/zao-mcp/target/release/zao-mcp"
```

**Windows PowerShell**

```powershell
$binary = (Resolve-Path 'native/zao-mcp/target/release/zao-mcp.exe').Path
codex mcp add zao --env ZAO_MCP_PORT=8765 -- $binary
```

其他支持 stdio 的客户端可将 `command` 设为该程序的绝对路径，无需参数。在客户端启动进程的环境变量中设置端口。程序不读取任意服务 URL，只访问 `http://127.0.0.1` 上指定的端口。请确认本机对应端口运行的是可信工作台。代理和重定向均被禁用。

在打开本仓库的新 Codex 会话中试用以下请求。技能文件本身不会自动注册 MCP 连接。

> $zao-workbench 调用 zao_health 报告监听端口和作业权限，再用 zao_inspect 检查阿司匹林 CC(=O)Oc1ccccc1C(=O)O 和乙醇 CCO，分别说明能否解析和能否编码。

> $zao-workbench 用 zao_analyze 以阿司匹林 CC(=O)Oc1ccccc1C(=O)O 为参照比较乙醇 CCO，检查两者是否含有 c1ccccc1。再生成 3 个阿司匹林候选构象，报告实际保留数和收敛情况。

## 2. 工具与数据边界

| 默认工具 | 示例参数 | 结果与限制 |
| --- | --- | --- |
| `zao_health` | `{}` | 本机连接状态、端口、任务权限。无需下载权重 |
| `zao_inspect` | `{"smiles":["CCO","CC(=O)Oc1ccccc1C(=O)O"]}` | 最多 36 条。给出结构解析和编码域检查 |
| `zao_preflight` | `{"smiles":["CCO","CCN"],"y":[1,2]}` | 最多 200 条。检查实际评估行数、标签冲突、母核与骨架 |
| `zao_analyze` | `{"smiles":["CCO","CCN"],"query":"CCO","smarts":"[OH]"}` | 最多 32 条。分子描述符、PAINS 提醒、指纹相似度与子结构匹配 |
| `zao_conformers` | `{"smiles":"CCCO","count":3}` | 一次一个分子，尝试 1–8 个构象。返回力场、能量单位和收敛状态 |
| `zao_libraries` | `{"offset":0}` | 每页最多 100 个库。用 `usable` 筛选可用的 `stem` |
| `zao_molecules` | `{"library":"demo","offset":0,"limit":20}` | 换成实际库名，每页 1–50 行，可通过 `q` 筛选名称。索引从 0 开始 |
| `zao_job` | `{"job_id":"abcde12345"}` | 换成真实任务 ID。返回进度及编码或检索摘要。服务重启后内存任务会失效 |

批量分子工具均可提供逐行对应的 `names`。每条 SMILES 上限 2048 字节，名称上限 128 字节。HTTP 响应上限 4 MiB，工具结果在分页与精简后上限 128 KiB。进程最多同时发起两条 HTTP 请求。若结果太大，可以减小批次或分页读取。

**隐私**。程序没有文件上传、外部数据库查询、任意文件读写、清空历史或关闭服务等工具。工作台和 MCP 之间的请求仅发送给本机。SMILES、名称、性质、目标值和命中记录可能进入 AI 客户端的对话或模型上下文，处理保密数据前请核对所用客户端的数据策略。

## 3. 可选任务权限

默认无法调用提交任务的工具。确需提交时，在 MCP 客户端启动该进程的环境中增加 `ZAO_MCP_ALLOW_JOBS=1`，然后重启连接。其他值均不会启用。用 `zao_health` 核对 `jobs_enabled`，客户端应重新获取工具列表。

- `zao_encode` 接收 `{"smiles":["CC(=O)Oc1ccccc1C(=O)O"],"num_conformers":3}`，每批 1–36 个分子，使用本机引擎，写入任务历史和独立命名的 `zao_mcp_*.npy`、`.csv`。
- `zao_search` 接收 `{"library":"demo","query_index":0,"top_k":5}`，也可将 `query_index` 改为 `query_smiles`。两者只能选一个。库内查询排除自身，返回 1–50 个候选上限。写入任务历史，关闭 CSV 自动导出。新分子需先编码。
- 两种编码路径的 `num_conformers` 范围均为 1–10，默认 10。工作台加载模型时可能需要联网取得已授权的权重。如需离线运行，请预先缓存权重并在工作台环境设置 `HF_HUB_OFFLINE=1`。
- 提交后用 `zao_job` 轮询至 `done`、`error` 或 `cancelled`。工具超时或退出客户端不会自动撤销独立运行的任务。请先查看工作台的「任务与历史」，以免重复提交。

## 4. 排查与验证

- 命令行单独运行程序后没有提示属于正常情况。它等待客户端的 JSON-RPC 消息。端口不匹配时，请核对启动工作台和注册程序使用的端口。
- 新的分子分析接口返回 404 时，检查服务是否仍在使用更新前的代码。先在工作台虚拟环境执行 `python -m pip install -r requirements.txt`，再重启服务。最新依赖包含数据库查询使用的 `polite-http==0.1.5`。
- 构建指定了 `CARGO_TARGET_DIR` 时，请改用该目录下的程序绝对路径。要移除通过上述命令注册的连接，可使用 `codex mcp remove zao`。
- 在仓库根目录运行 `cargo test --locked --manifest-path native/zao-mcp/Cargo.toml`。集成测试会启动实际二进制，验证初始化、工具发现、只读限制、重定向拒绝和任务请求。HTTP 对端是临时本机模拟服务，测试不会运行 ZAO 推理。
