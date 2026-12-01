---
name: Bug 报告 / Bug Report
about: 工作台、脚本或文档出现异常时提交
title: "[Bug] "
labels: bug
assignees: ''
---

## 症状

<!-- 发生了什么？期望发生什么？ -->

## 复现步骤

1.
2.
3.

## 环境信息

请附上 `python scripts/doctor.py --json` 的输出（可删去敏感路径）：

```text
粘贴在这里
```

并补充：

- 操作系统与架构：
- Python 版本：
- PyTorch / CUDA：
- `zao` / RDKit 版本：
- 启动方式（快捷方式 / uvicorn / 脚本）：
- 引擎（本机 / WSL2 全 GPU）：

## 报错与日志

- 完整报错栈：
- 若是异步任务，贴出 `GET /api/jobs/<job_id>` 返回的 `status`、`logs`、`error`：
- 相关截图（如有）：

## 最小复现数据

<!-- 1–3 个 SMILES 或几行 CSV；不要粘贴含敏感信息的完整数据集 -->

## 已尝试的排查

<!-- 例如 docs/TROUBLESHOOTING.md 中对应章节的处理结果 -->
