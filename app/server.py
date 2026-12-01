"""FastAPI backend for ZAO 分子工作台 with local and WSL2 engines."""

from __future__ import annotations

import csv
import ctypes
import gc
import io
import json
import math
import os
import platform
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import zao as zao_pkg
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from zao import ZAOClassifier, ZAORegressor, ZAOTransformer, scaffold_groups
from zao.predictors.estimator import default_features
from zao.preprocess.standardize import standardize_smiles

from .egmof_bridge import (
    CAPPING_MODES,
    DEFAULT_SUBPROCESS_TIMEOUT_SEC,
    DEMO_EGMOF_MOFS,
    ProcessCancelled,
    build_egmof_rs_command,
    detect_egmof_environment,
    extract_organic_linkers,
    parse_egmof_csv,
    parse_egmof_stdout_metrics,
    run_isolated_cif_build,
    run_streaming_process,
    save_egmof_config,
    validate_egmof_config,
)
from .local_guard import LocalOnlyGuard

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUTS_DIR = WORKSPACE_DIR / "outputs"
MODELS_DIR = WORKSPACE_DIR / "models"
JOBS_DIR = WORKSPACE_DIR / "jobs"
LOGS_DIR = WORKSPACE_DIR / "logs"

for _d in (OUTPUTS_DIR, MODELS_DIR, JOBS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

IS_WINDOWS = platform.system() == "Windows"
IS_MACOS = platform.system() == "Darwin"
IS_LINUX = platform.system() == "Linux"

app = FastAPI(title="ZAO 分子工作台", version=zao_pkg.__version__)
# Loopback-only API: refuse DNS-rebinding hosts and cross-site writes (see app/local_guard.py).
app.add_middleware(LocalOnlyGuard)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_job_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
# Jobs that can be cancelled through POST /api/jobs/{job_id}/cancel (currently EGMOF subprocess jobs).
_cancel_events: dict[str, threading.Event] = {}
_win_transformer: ZAOTransformer | None = None
_win_transformer_key: tuple[int, int, int, int] | None = None
_wsl_status_cache: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Built-in presets & demo datasets
# ---------------------------------------------------------------------------

ENCODE_PRESETS = {
    "classic_drugs": {
        "label": "经典小分子药物 (8 个)",
        "items": [
            {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
            {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
            {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1"},
            {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C"},
            {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1"},
            {"name": "Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"},
            {"name": "Sildenafil", "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12"},
            {"name": "Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
        ],
    },
    "kinase_inhibitors": {
        "label": "激酶抑制剂 (6 个)",
        "items": [
            {"name": "Gefitinib", "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"},
            {"name": "Erlotinib", "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"},
            {"name": "Lapatinib", "smiles": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1"},
            {"name": "Imatinib", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"},
            {"name": "Dasatinib", "smiles": "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1"},
            {"name": "Sorafenib", "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"},
        ],
    },
}

TRAIN_DEMO_ESOL = [
    {"name": "Paracetamol", "smiles": "CC(=O)Nc1ccc(O)cc1", "logS": -1.04},
    {"name": "Caffeine", "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "logS": -0.96},
    {"name": "Theophylline", "smiles": "Cn1c(=O)c2[nH]cnc2n(C)c1=O", "logS": -1.39},
    {"name": "Aspirin", "smiles": "CC(=O)Oc1ccccc1C(=O)O", "logS": -1.66},
    {"name": "Salicylic acid", "smiles": "O=C(O)c1ccccc1O", "logS": -1.80},
    {"name": "Phenobarbital", "smiles": "CCC1(c2ccccc2)C(=O)NC(=O)NC1=O", "logS": -2.32},
    {"name": "Carbamazepine", "smiles": "NC(=O)N1c2ccccc2C=Cc2ccccc21", "logS": -3.14},
    {"name": "Phenytoin", "smiles": "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1", "logS": -3.99},
    {"name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "logS": -3.59},
    {"name": "Naproxen", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "logS": -4.16},
    {"name": "Indomethacin", "smiles": "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1", "logS": -5.06},
    {"name": "Diclofenac", "smiles": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl", "logS": -5.09},
    {"name": "Celecoxib", "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1", "logS": -4.92},
    {"name": "Furosemide", "smiles": "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl", "logS": -3.72},
    {"name": "Sulfamethoxazole", "smiles": "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "logS": -2.62},
    {"name": "Trimethoprim", "smiles": "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC", "logS": -2.86},
    {"name": "Ciprofloxacin", "smiles": "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O", "logS": -3.60},
    {"name": "Metoprolol", "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1", "logS": -1.20},
    {"name": "Propranolol", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12", "logS": -3.63},
    {"name": "Atenolol", "smiles": "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "logS": -1.30},
    {"name": "Diazepam", "smiles": "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc21", "logS": -3.75},
    {"name": "Lorazepam", "smiles": "O=C1NC(O)N=C(c2ccccc2Cl)c2cc(Cl)ccc21", "logS": -3.60},
    {"name": "Warfarin", "smiles": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "logS": -4.26},
    {"name": "Ketoconazole", "smiles": "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1", "logS": -4.80},
]

SCAFFOLD_PRESET = [
    {"name": "Aspirin (苯环)", "smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    {"name": "Isoniazid (吡啶)", "smiles": "NNC(=O)c1ccncc1"},
    {"name": "Nicotinamide (吡啶)", "smiles": "NC(=O)c1cccnc1"},
    {"name": "Cyclohexyl-acid (环己烷)", "smiles": "O=C(O)CC1CCCCC1"},
    {"name": "Piperidine-amide (哌啶)", "smiles": "CC(=O)N1CCCCC1"},
    {"name": "Indole-3-acetic (吲哚)", "smiles": "O=C(O)Cc1c[nH]c2ccccc12"},
    {"name": "Benzimidazole-deriv (苯并咪唑)", "smiles": "Cc1nc2ccccc2[nH]1"},
    {"name": "Ibuprofen (对位烷基苯)", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"},
    {"name": "Naproxen (萘环)", "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1"},
    {"name": "Propranolol (萘氧链)", "smiles": "CC(C)NCC(O)COc1cccc2ccccc12"},
    {"name": "Valproic acid (无环)", "smiles": "CCCC(CCC)C(=O)O"},
    {"name": "Gabapentin-open (无环对照)", "smiles": "CC(C)CC(=O)NCC(=O)O"},
]


# ---------------------------------------------------------------------------
# Helpers: Hardware telemetry, WSL2 routing, SVG rendering, safety
# ---------------------------------------------------------------------------


def to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def safe_filename(name: str, default: str = "zao_output") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", name.strip()).strip("_.")
    return cleaned or default


def _get_ram_info_windows() -> dict[str, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return {
        "total_gb": round(stat.ullTotalPhys / (1024 ** 3), 2),
        "avail_gb": round(stat.ullAvailPhys / (1024 ** 3), 2),
        "used_percent": float(stat.dwMemoryLoad),
    }


def _get_ram_info_macos() -> dict[str, float]:
    page_size = os.sysconf("SC_PAGE_SIZE")
    total_bytes = os.sysconf("SC_PHYS_PAGES") * page_size
    free_pages = 0
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        stats = {}
        for line in out.splitlines():
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            stats[key.strip()] = val.strip().rstrip(".")
        free_pages = int(stats.get("Pages free", "0") or 0) + int(stats.get("Pages inactive", "0") or 0)
    except Exception:
        pass
    avail_bytes = free_pages * page_size
    total_gb = total_bytes / (1024 ** 3)
    avail_gb = avail_bytes / (1024 ** 3)
    used_percent = 100.0 * (1 - avail_gb / total_gb) if total_gb else 0.0
    return {
        "total_gb": round(total_gb, 2),
        "avail_gb": round(avail_gb, 2),
        "used_percent": round(used_percent, 1),
    }


def _get_ram_info_linux() -> dict[str, float]:
    info = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, val = line.partition(":")
                info[key.strip()] = int(val.strip().split()[0])  # kB
    except Exception:
        pass
    total_kb = info.get("MemTotal", 0)
    avail_kb = info.get("MemAvailable", info.get("MemFree", 0))
    total_gb = total_kb / (1024 ** 2)
    avail_gb = avail_kb / (1024 ** 2)
    used_percent = 100.0 * (1 - avail_gb / total_gb) if total_gb else 0.0
    return {
        "total_gb": round(total_gb, 2),
        "avail_gb": round(avail_gb, 2),
        "used_percent": round(used_percent, 1),
    }


def get_ram_info() -> dict[str, float]:
    try:
        if IS_WINDOWS:
            return _get_ram_info_windows()
        if IS_MACOS:
            return _get_ram_info_macos()
        return _get_ram_info_linux()
    except Exception:
        return {"total_gb": 0.0, "avail_gb": 0.0, "used_percent": 0.0}


def get_gpu_info() -> dict[str, Any]:
    creationflags = subprocess.CREATE_NO_WINDOW if IS_WINDOWS else 0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free,temperature.gpu,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=creationflags,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "available": True,
            "name": first[0].strip(),
            "vram_used_mib": round(float(first[1].strip())),
            "vram_total_mib": round(float(first[2].strip())),
            "vram_free_mib": round(float(first[3].strip())),
            "temp_c": round(float(first[4].strip())),
            "util_percent": round(float(first[5].strip())),
            "driver": first[6].strip(),
        }
    except Exception:
        # Check for MPS on macOS when NVIDIA telemetry is unavailable.
        if IS_MACOS and torch.backends.mps.is_available():
            return {"available": False, "apple_mps": True}
        return {"available": False}


def check_wsl_status(force: bool = False) -> dict[str, Any]:
    global _wsl_status_cache
    if _wsl_status_cache is not None and not force:
        return _wsl_status_cache
    if not IS_WINDOWS:
        # WSL2 只存在于 Windows；macOS / Linux 上直接报告不可用，前端会自动回退到本机引擎。
        _wsl_status_cache = {"available": False, "error": "WSL2 仅支持 Windows 系统"}
        return _wsl_status_cache
    try:
        cmd = (
            "~/zao-workspace/.venv/bin/python -c "
            "\"import importlib.metadata as m, shutil, subprocess; "
            "nv = m.version('nvmolkit'); zv = m.version('zao'); "
            "gpu = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).returncode == 0 if shutil.which('nvidia-smi') else False; "
            "print(gpu, nv, zv)\""
        )
        res = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", cmd],
            capture_output=True,
            text=True,
            timeout=25,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            parts = res.stdout.strip().splitlines()[-1].split()
            _wsl_status_cache = {
                "available": parts[0] == "True",
                "nvmolkit": parts[1] if len(parts) > 1 else "ok",
                "zao": parts[2] if len(parts) > 2 else "0.1.0",
            }
        else:
            _wsl_status_cache = {"available": False, "error": res.stderr.strip()[:200]}
    except Exception as exc:
        _wsl_status_cache = {"available": False, "error": str(exc)}
    return _wsl_status_cache


def check_hf_weights_cached() -> bool:
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--syntheticgestalt--zao"
    if not hub_dir.exists():
        return False
    return any(hub_dir.rglob("model.safetensors"))


def unload_windows_model() -> bool:
    global _win_transformer, _win_transformer_key
    was_loaded = _win_transformer is not None
    _win_transformer = None
    _win_transformer_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif IS_MACOS and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return was_loaded


def _pick_local_device() -> str:
    """Best inference device for the local (non-WSL2) engine on this OS."""
    if torch.cuda.is_available():
        return "cuda"
    if IS_MACOS and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_windows_transformer(num_conformers: int, batch_size: int, chunk_size: int, n_jobs: int) -> ZAOTransformer:
    global _win_transformer, _win_transformer_key
    key = (num_conformers, batch_size, chunk_size, n_jobs)
    if _win_transformer is None or _win_transformer_key != key:
        unload_windows_model()
        _win_transformer = ZAOTransformer(
            device=_pick_local_device(),
            conformer_backend="cpu",
            num_conformers=num_conformers,
            batch_size=batch_size,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
        )
        _win_transformer_key = key
    return _win_transformer


def mol_to_svg(mol: Chem.Mol, width: int = 190, height: int = 125) -> str:
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def inspect_single_molecule(smi: str, name: str) -> dict[str, Any]:
    raw_mol = Chem.MolFromSmiles(smi)
    if raw_mol is None:
        return {
            "name": name,
            "smiles": smi,
            "canonical_smiles": None,
            "eligible": False,
            "reason": "SMILES 无法解析",
            "mw": None,
            "atoms_with_h": None,
            "formula": None,
            "svg": None,
        }

    svg = mol_to_svg(raw_mol)
    mw_raw = Descriptors.MolWt(raw_mol)
    formula = rdMolDescriptors.CalcMolFormula(raw_mol)
    std = standardize_smiles(smi)
    if std is None:
        reason = "分子量不在 (100, 1000) Da" if not (100.0 < mw_raw < 1000.0) else "分子标准化未通过"
        return {
            "name": name,
            "smiles": smi,
            "canonical_smiles": Chem.MolToSmiles(raw_mol),
            "eligible": False,
            "reason": reason,
            "mw": round(mw_raw, 2),
            "atoms_with_h": Chem.AddHs(raw_mol).GetNumAtoms(),
            "formula": formula,
            "svg": svg,
        }

    std_mol = Chem.AddHs(Chem.MolFromSmiles(std))
    n_atoms = std_mol.GetNumAtoms()
    mw = Descriptors.MolWt(std_mol)
    if n_atoms > 100:
        eligible = False
        reason = f"含氢原子数 {n_atoms} > 100"
    elif AllChem.MMFFGetMoleculeProperties(std_mol) is None:
        eligible = False
        reason = "缺少 MMFF94 力场参数"
    else:
        eligible = True
        reason = "可编码"

    return {
        "name": name,
        "smiles": smi,
        "canonical_smiles": std,
        "eligible": eligible,
        "reason": reason,
        "mw": round(mw, 2),
        "atoms_with_h": n_atoms,
        "formula": formula,
        "svg": svg,
    }


def compute_pca_2d(valid_emb: np.ndarray) -> tuple[list[list[float]], list[float]]:
    n = valid_emb.shape[0]
    if n == 0:
        return [], [0.0, 0.0]
    if n == 1:
        return [[0.0, 0.0]], [1.0, 0.0]
    centered = valid_emb - valid_emb.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    if coords.shape[1] < 2:
        coords = np.hstack([coords, np.zeros((n, 2 - coords.shape[1]), dtype=np.float32)])
    var = s ** 2
    total_var = float(var.sum()) if float(var.sum()) > 1e-12 else 1.0
    ratio = [float(var[i] / total_var) if i < len(var) else 0.0 for i in range(2)]
    return coords.tolist(), ratio


def compute_cosine_matrix(valid_emb: np.ndarray) -> list[list[float]]:
    if valid_emb.shape[0] == 0:
        return []
    norms = np.linalg.norm(valid_emb, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    unit = valid_emb / norms
    return np.clip(unit @ unit.T, -1.0, 1.0).tolist()


def list_recent_files(folder: Path, limit: int = 25) -> list[dict[str, Any]]:
    items = []
    for p in sorted(folder.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_file() and not p.name.endswith(".meta.json"):
            st = p.stat()
            items.append(
                {
                    "name": p.name,
                    "size_kb": round(st.st_size / 1024, 1),
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
            if len(items) >= limit:
                break
    return items


def list_saved_models() -> list[dict[str, Any]]:
    models = []
    for p in sorted(MODELS_DIR.glob("*.joblib"), key=lambda x: x.stat().st_mtime, reverse=True):
        meta_path = p.with_suffix(".meta.json")
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        models.append(
            {
                "name": p.stem,
                "filename": p.name,
                "size_kb": round(p.stat().st_size / 1024, 1),
                "engine": meta.get("engine", "windows"),
                "task_type": meta.get("task_type", "regression"),
                "n_samples": meta.get("n_samples"),
                "cv_scores": meta.get("cv_scores", {}),
                "metrics": meta.get("metrics", {}),
                "created_at": meta.get(
                    "created_at",
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime)),
                ),
            }
        )
    return models


def append_job_log(job_id: str, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    _jobs[job_id]["logs"].append(f"[{ts}] {msg}")


def run_wsl_job(job_id: str, req_payload: dict[str, Any]) -> dict[str, Any]:
    """Unload the local model, run the WSL2 worker, and stream its progress log."""
    if not IS_WINDOWS:
        raise RuntimeError("WSL2 引擎仅支持 Windows 系统，请切换到本机引擎")
    if unload_windows_model():
        append_job_log(job_id, "已卸载本机模型并清理 GPU 缓存，为 WSL2 腾出显存")

    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    req_file = job_dir / "request.json"
    log_file = job_dir / "progress.log"
    res_file = job_dir / "result.json"

    req_file.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

    worker_wsl = to_wsl_path(Path(__file__).resolve().parent / "wsl_worker.py")
    job_dir_wsl = to_wsl_path(job_dir)
    cmd = [
        "wsl",
        "-d",
        "Ubuntu",
        "--",
        "bash",
        "-lc",
        f"~/zao-workspace/.venv/bin/python '{worker_wsl}' --job-dir '{job_dir_wsl}'",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    seen_lines = 0
    while proc.poll() is None:
        if log_file.exists():
            lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            if len(lines) > seen_lines:
                for line in lines[seen_lines:]:
                    _jobs[job_id]["logs"].append(line)
                seen_lines = len(lines)
        time.sleep(0.35)

    stdout_rest = proc.stdout.read() if proc.stdout else ""
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines[seen_lines:]:
            _jobs[job_id]["logs"].append(line)

    if res_file.exists():
        data = json.loads(res_file.read_text(encoding="utf-8"))
        if data.get("ok"):
            return data
        raise RuntimeError(data.get("error", "WSL2 计算任务失败"))

    raise RuntimeError(f"WSL2 计算进程异常退出 (code={proc.returncode}): {stdout_rest[-400:]}")


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class InspectRequest(BaseModel):
    smiles: list[str]
    names: list[str] | None = None


class EncodeRequest(BaseModel):
    engine: str = "windows"
    smiles: list[str]
    names: list[str] | None = None
    num_conformers: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=128)
    chunk_size: int = Field(default=200, ge=10, le=5000)
    n_jobs: int = Field(default=4, ge=1, le=16)
    save_prefix: str = "zao_embeddings"


class TrainRequest(BaseModel):
    engine: str = "windows"
    smiles: list[str]
    y: list[Any]
    task_type: str = "regression"
    model_name: str = "zao_model"
    n_trials: int = Field(default=10, ge=5, le=200)
    cv: int = Field(default=5, ge=2, le=10)
    scoring: str | None = None
    search_blocks: bool = True
    use_zao: bool = True
    use_mordred: bool = False
    num_conformers: int = Field(default=10, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=128)
    chunk_size: int = Field(default=200, ge=10, le=5000)
    n_jobs: int = Field(default=4, ge=1, le=16)


class PredictRequest(BaseModel):
    model_name: str
    smiles: list[str]
    names: list[str] | None = None


class ScaffoldRequest(BaseModel):
    smiles: list[str]
    names: list[str] | None = None
    scaffold_type: str = "generic"
    split_mode: str = "kfold"
    n_splits: int = Field(default=5, ge=2, le=20)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.95)


class OpenFolderRequest(BaseModel):
    folder: str = "outputs"


class EgmofConfigRequest(BaseModel):
    egmof_rs_bin: str = ""
    models_dir: str = ""
    egmof_repo_dir: str = ""
    egmof_python_bin: str = ""


MAX_EGMOF_MOFS = 5000
MAX_EGMOF_CIF_MOFS = 500
MAX_EGMOF_NAME_LEN = 4096


class EgmofGenerateRequest(BaseModel):
    target: float = 25.0
    num_samples: int = Field(default=64, ge=1, le=2048)
    sampler: str = "ddim"
    steps: int = Field(default=50, ge=1, le=1000)
    topk: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=1.0, gt=0.0, le=5.0)
    max_len: int = Field(default=64, ge=8, le=256)
    wmse_target: float = Field(default=0.5, gt=0.0, le=50.0)
    device: str = "auto"
    seed: int = 42
    capping_mode: str = "auto"
    deduplicate: bool = True
    timeout_sec: int = Field(default=DEFAULT_SUBPROCESS_TIMEOUT_SEC, ge=30, le=86400)


class EgmofExtractRequest(BaseModel):
    mofs: list[Any] = Field(max_length=MAX_EGMOF_MOFS)
    capping_mode: str = "auto"
    deduplicate: bool = True
    save_csv: bool = True


class EgmofBuildCifRequest(BaseModel):
    mof_names: list[str] = Field(max_length=MAX_EGMOF_CIF_MOFS)
    opt_engine: str = "mmff"
    timeout_sec: int = Field(default=DEFAULT_SUBPROCESS_TIMEOUT_SEC, ge=30, le=86400)


def _egmof_output_stamp(job_id: str | None = None) -> str:
    """Timestamp plus a unique suffix, so two requests in the same second never share a file."""
    return f"{time.strftime('%Y%m%d_%H%M%S')}_{job_id or uuid.uuid4().hex[:6]}"


def _new_cancellable_job(kind: str) -> tuple[str, threading.Event]:
    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "job_id": job_id,
        "kind": kind,
        "status": "queued",
        "logs": [],
        "result": None,
        "error": None,
    }
    event = threading.Event()
    _cancel_events[job_id] = event
    return job_id, event


def _mark_job_cancelled(job_id: str) -> None:
    _jobs[job_id]["status"] = "cancelled"
    _jobs[job_id]["error"] = "任务已取消"


def _write_egmof_linkers_csv(linkers: list[dict[str, Any]], csv_path: Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "linker_id",
                "source_kind",
                "cn",
                "caps_applied",
                "capped_smiles",
                "cap_confidence",
                "mof_count",
                "best_wmse",
                "best_pred_value",
                "zao_eligible",
                "zao_reason",
                "mw",
                "source_mofs",
            ]
        )
        for item in linkers:
            insp = item.get("inspection") or {}
            src_names = "; ".join(s.get("filename", "") for s in item.get("source_mofs", []))
            writer.writerow(
                [
                    item.get("linker_id", ""),
                    item.get("source_kind", ""),
                    item.get("cn", ""),
                    item.get("caps_applied", ""),
                    item.get("capped_smiles", ""),
                    item.get("cap_confidence") or "",
                    item.get("mof_count", 0),
                    "" if item.get("best_wmse") is None else f"{item['best_wmse']:.6f}",
                    "" if item.get("best_pred_value") is None else f"{item['best_pred_value']:.6f}",
                    insp.get("eligible", ""),
                    insp.get("reason", ""),
                    "" if insp.get("mw") is None else insp.get("mw"),
                    src_names,
                ]
            )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def read_index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(str(Path(__file__).resolve().parent / "zao.ico"))


@app.get("/api/health")
def health():
    return {"status": "ok", "pid": os.getpid()}


@app.get("/api/system")
def system_status(refresh_wsl: bool = False):
    return {
        "platform": platform.system(),
        "gpu": get_gpu_info(),
        "ram": get_ram_info(),
        "windows": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "zao": zao_pkg.__version__,
            "model_loaded": _win_transformer is not None and getattr(_win_transformer, "_model", None) is not None,
            "weights_cached": check_hf_weights_cached(),
        },
        "wsl2": check_wsl_status(force=refresh_wsl),
        "egmof": detect_egmof_environment(WORKSPACE_DIR, probe_binary=False),
        "outputs": list_recent_files(OUTPUTS_DIR),
        "models": list_saved_models(),
    }


@app.get("/api/presets")
def get_presets():
    return {
        "encode_presets": ENCODE_PRESETS,
        "train_demo_esol": TRAIN_DEMO_ESOL,
        "scaffold_preset": SCAFFOLD_PRESET,
    }


@app.post("/api/inspect")
def inspect_molecules(req: InspectRequest):
    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    limited = list(zip(req.smiles[:36], names[:36]))
    items = [inspect_single_molecule(smi.strip(), nm) for smi, nm in limited if smi.strip()]
    return {
        "total_received": len(req.smiles),
        "inspected": len(items),
        "items": items,
    }


@app.post("/api/parse-csv")
async def parse_csv(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="上传文件为空")

    fname = (file.filename or "").lower()
    if fname.endswith(".smi"):
        rows = []
        for idx, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            smi = parts[0]
            nm = parts[1] if len(parts) > 1 else f"Mol_{idx + 1}"
            rows.append({"name": nm, "smiles": smi})
        return {
            "columns": ["name", "smiles"],
            "row_count": len(rows),
            "smiles_col": "smiles",
            "target_candidates": [],
            "rows": rows,
        }

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise HTTPException(status_code=400, detail="无法识别 CSV 表头")
    columns = list(reader.fieldnames)
    rows = [dict(r) for r in reader]

    smiles_col = next(
        (c for c in columns if c.lower() in ("smiles", "smi", "canonical_smiles", "mol")),
        columns[0],
    )
    target_candidates = [c for c in columns if c != smiles_col]
    return {
        "columns": columns,
        "row_count": len(rows),
        "smiles_col": smiles_col,
        "target_candidates": target_candidates,
        "rows": rows,
    }


@app.post("/api/encode")
def start_encode(req: EncodeRequest):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    if req.engine not in ("windows", "wsl2"):
        raise HTTPException(status_code=400, detail="engine 必须为 windows 或 wsl2")
    if req.engine == "wsl2" and not IS_WINDOWS:
        raise HTTPException(status_code=400, detail="WSL2 引擎仅支持 Windows 系统，请使用本机引擎")

    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "job_id": job_id,
        "kind": "encode",
        "status": "queued",
        "logs": [],
        "result": None,
        "error": None,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    prefix = safe_filename(req.save_prefix, "zao_embeddings")
    npy_path = OUTPUTS_DIR / f"{prefix}_{ts}.npy"
    csv_path = OUTPUTS_DIR / f"{prefix}_{ts}.csv"

    def worker():
        with _job_lock:
            _jobs[job_id]["status"] = "running"
            try:
                if req.engine == "wsl2":
                    res = run_wsl_job(
                        job_id,
                        {
                            "task": "encode",
                            "smiles": req.smiles,
                            "names": names,
                            "num_conformers": req.num_conformers,
                            "batch_size": req.batch_size,
                            "chunk_size": req.chunk_size,
                            "n_jobs": req.n_jobs,
                            "output_npy": to_wsl_path(npy_path),
                            "output_csv": to_wsl_path(csv_path),
                        },
                    )
                else:
                    append_job_log(
                        job_id,
                        f"本机引擎开始编码，共 {len(req.smiles)} 个分子 "
                        f"（RDKit CPU 构象与本机推理，batch_size={req.batch_size}）",
                    )
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    tf = get_windows_transformer(req.num_conformers, req.batch_size, req.chunk_size, req.n_jobs)
                    X = tf.transform(req.smiles)
                    elapsed = time.perf_counter() - t0
                    peak_vram = (
                        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                    )

                    np.save(npy_path, X)
                    with csv_path.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["name", "smiles"] + [f"zao{i}" for i in range(X.shape[1])])
                        for nm, smi, row in zip(names, req.smiles, X, strict=True):
                            writer.writerow([nm, smi] + ["" if np.isnan(v) else f"{float(v):.9g}" for v in row])

                    valid_mask = ~np.isnan(X[:, 0])
                    valid_indices = [int(i) for i in np.flatnonzero(valid_mask)]
                    failed_indices = [int(i) for i in np.flatnonzero(~valid_mask)]
                    norms = [None if np.isnan(row[0]) else float(np.linalg.norm(row)) for row in X]
                    previews = [
                        [] if np.isnan(row[0]) else [round(float(v), 5) for v in row[:4]]
                        for row in X
                    ]
                    valid_emb = X[valid_mask]
                    pca_coords_valid, pca_ratio = compute_pca_2d(valid_emb)
                    pca_points = [
                        {
                            "index": orig_idx,
                            "name": names[orig_idx],
                            "smiles": req.smiles[orig_idx],
                            "x": pca_coords_valid[idx_in_valid][0],
                            "y": pca_coords_valid[idx_in_valid][1],
                            "norm": norms[orig_idx],
                        }
                        for idx_in_valid, orig_idx in enumerate(valid_indices)
                    ]
                    sim_limit = min(len(valid_indices), 60)
                    res = {
                        "ok": True,
                        "engine": "windows",
                        "conformer_backend": "cpu",
                        "total_count": len(req.smiles),
                        "valid_count": len(valid_indices),
                        "failed_indices": failed_indices,
                        "dim": int(X.shape[1]),
                        "elapsed_sec": round(elapsed, 2),
                        "peak_vram_mib": round(peak_vram, 1),
                        "output_npy_name": npy_path.name,
                        "output_csv_name": csv_path.name,
                        "rows": [
                            {
                                "index": i,
                                "name": names[i],
                                "smiles": req.smiles[i],
                                "ok": bool(valid_mask[i]),
                                "norm": None if norms[i] is None else round(norms[i], 4),
                                "preview": previews[i],
                            }
                            for i in range(len(req.smiles))
                        ],
                        "pca": {"points": pca_points, "explained_ratio": [round(r, 4) for r in pca_ratio]},
                        "cosine": {
                            "names": [names[i] for i in valid_indices[:sim_limit]],
                            "matrix": compute_cosine_matrix(valid_emb[:sim_limit]),
                        },
                    }
                    append_job_log(
                        job_id,
                        f"编码完成：成功 {len(valid_indices)}/{len(req.smiles)}，耗时 {elapsed:.2f}s，峰值显存 {peak_vram:.1f} MiB",
                    )

                _jobs[job_id]["result"] = res
                _jobs[job_id]["status"] = "done"
            except Exception as exc:
                append_job_log(job_id, f"任务失败：{exc}")
                _jobs[job_id]["error"] = str(exc)
                _jobs[job_id]["status"] = "error"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/train")
def start_train(req: TrainRequest):
    if len(req.smiles) < req.cv or len(req.smiles) != len(req.y):
        raise HTTPException(status_code=400, detail="SMILES 与标签数量不匹配，或样本数少于交叉验证折数")
    if req.task_type not in ("regression", "classification"):
        raise HTTPException(status_code=400, detail="task_type 必须为 regression 或 classification")
    if req.engine == "wsl2" and not IS_WINDOWS:
        raise HTTPException(status_code=400, detail="WSL2 引擎仅支持 Windows 系统，请使用本机引擎")

    # Check scaffold diversity before starting training.
    try:
        groups = scaffold_groups(req.smiles)
        n_unique_scaffolds = len(set(groups))
        if n_unique_scaffolds < req.cv:
            raise HTTPException(
                status_code=400,
                detail=f"数据集仅包含 {n_unique_scaffolds} 种独特分子骨架，不足以做 {req.cv} 折骨架划分（请降低 cv 至 ≤ {n_unique_scaffolds}）",
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"存在无法解析的 SMILES：{exc}") from exc

    model_stem = safe_filename(req.model_name, f"zao_{req.task_type}")
    model_path = MODELS_DIR / f"{model_stem}.joblib"
    meta_path = MODELS_DIR / f"{model_stem}.meta.json"

    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "job_id": job_id,
        "kind": "train",
        "status": "queued",
        "logs": [],
        "result": None,
        "error": None,
    }

    def worker():
        with _job_lock:
            _jobs[job_id]["status"] = "running"
            try:
                if req.engine == "wsl2":
                    res = run_wsl_job(
                        job_id,
                        {
                            "task": "train",
                            "smiles": req.smiles,
                            "y": req.y,
                            "task_type": req.task_type,
                            "n_trials": req.n_trials,
                            "cv": req.cv,
                            "scoring": req.scoring,
                            "search_blocks": req.search_blocks,
                            "use_zao": req.use_zao,
                            "use_mordred": req.use_mordred,
                            "num_conformers": req.num_conformers,
                            "batch_size": req.batch_size,
                            "chunk_size": req.chunk_size,
                            "n_jobs": req.n_jobs,
                            "model_path": to_wsl_path(model_path),
                        },
                    )
                else:
                    append_job_log(
                        job_id,
                        f"本机引擎开始训练 {req.task_type} 模型，共 {len(req.smiles)} 个样本，"
                        f"n_trials={req.n_trials}, cv={req.cv}, use_zao={req.use_zao}, use_mordred={req.use_mordred}",
                    )
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                    zao_arg = (
                        get_windows_transformer(req.num_conformers, req.batch_size, req.chunk_size, req.n_jobs)
                        if req.use_zao
                        else False
                    )
                    features = default_features(zao=zao_arg, mordred=req.use_mordred, n_jobs=req.n_jobs)
                    cls = ZAOClassifier if req.task_type == "classification" else ZAORegressor
                    est = cls(
                        features=features,
                        n_trials=req.n_trials,
                        cv=req.cv,
                        scoring=req.scoring or None,
                        search_blocks=req.search_blocks,
                        n_jobs=req.n_jobs,
                    )
                    t0 = time.perf_counter()
                    y_arr = [float(v) for v in req.y] if req.task_type == "regression" else list(req.y)
                    est.fit(req.smiles, y_arr)
                    pred = est.predict(req.smiles)
                    elapsed = time.perf_counter() - t0
                    peak_vram = (
                        torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                    )

                    joblib.dump(est, model_path)
                    cv_scores = {
                        name: round(float(learner.best_score_), 4)
                        for name, learner in zip(
                            [n for n, _ in est.model_.estimators], est.model_.estimators_, strict=True
                        )
                    }
                    valid_pairs = [
                        (y_arr[i], pred[i])
                        for i in range(len(req.smiles))
                        if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
                    ]
                    metrics = {}
                    parity = []
                    if req.task_type == "regression" and valid_pairs:
                        yt = np.array([a for a, _ in valid_pairs], dtype=float)
                        yp = np.array([b for _, b in valid_pairs], dtype=float)
                        metrics = {
                            "r2": round(float(r2_score(yt, yp)), 4),
                            "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
                            "mae": round(float(mean_absolute_error(yt, yp)), 4),
                        }
                        parity = [
                            {"smiles": req.smiles[i], "actual": float(y_arr[i]), "predicted": float(pred[i])}
                            for i in range(len(req.smiles))
                            if pred[i] is not None and not (isinstance(pred[i], float) and math.isnan(pred[i]))
                        ]
                    elif req.task_type == "classification" and valid_pairs:
                        yt = [a for a, _ in valid_pairs]
                        yp = [b for _, b in valid_pairs]
                        metrics = {
                            "accuracy": round(float(accuracy_score(yt, yp)), 4),
                            "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 4),
                        }

                    res = {
                        "ok": True,
                        "engine": "windows",
                        "task_type": req.task_type,
                        "model_name": model_stem,
                        "n_samples": len(req.smiles),
                        "cv_scores": cv_scores,
                        "blocks": est.blocks_,
                        "metrics": metrics,
                        "parity": parity,
                        "elapsed_sec": round(elapsed, 2),
                        "peak_vram_mib": round(peak_vram, 1),
                    }
                    append_job_log(job_id, f"训练完成：耗时 {elapsed:.2f}s，CV={cv_scores}，已保存至 {model_path.name}")

                meta = {
                    "engine": res["engine"],
                    "task_type": res["task_type"],
                    "n_samples": res["n_samples"],
                    "cv_scores": res["cv_scores"],
                    "blocks": res["blocks"],
                    "metrics": res["metrics"],
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                _jobs[job_id]["result"] = res
                _jobs[job_id]["status"] = "done"
            except Exception as exc:
                append_job_log(job_id, f"训练失败：{exc}")
                _jobs[job_id]["error"] = str(exc)
                _jobs[job_id]["status"] = "error"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/predict")
def start_predict(req: PredictRequest):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    model_stem = safe_filename(req.model_name, "")
    model_path = MODELS_DIR / f"{model_stem}.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f"未找到模型：{model_stem}")

    meta_path = model_path.with_suffix(".meta.json")
    engine = "windows"
    if meta_path.exists():
        try:
            engine = json.loads(meta_path.read_text(encoding="utf-8")).get("engine", "windows")
        except Exception:
            engine = "windows"

    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_csv = OUTPUTS_DIR / f"pred_{model_stem}_{ts}.csv"

    job_id = uuid.uuid4().hex[:10]
    _jobs[job_id] = {
        "job_id": job_id,
        "kind": "predict",
        "status": "queued",
        "logs": [],
        "result": None,
        "error": None,
    }

    def worker():
        with _job_lock:
            _jobs[job_id]["status"] = "running"
            try:
                if engine == "wsl2":
                    res = run_wsl_job(
                        job_id,
                        {
                            "task": "predict",
                            "smiles": req.smiles,
                            "names": names,
                            "model_path": to_wsl_path(model_path),
                            "output_csv": to_wsl_path(out_csv),
                        },
                    )
                else:
                    append_job_log(job_id, f"本机引擎开始预测，模型={model_stem}，分子数={len(req.smiles)}")
                    t0 = time.perf_counter()
                    est = joblib.load(model_path)
                    pred = est.predict(req.smiles)
                    elapsed = time.perf_counter() - t0

                    rows = []
                    with out_csv.open("w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["name", "smiles", "prediction"])
                        for i, (nm, smi, p) in enumerate(zip(names, req.smiles, pred, strict=True)):
                            if p is None or (isinstance(p, (float, np.floating)) and np.isnan(p)):
                                val = None
                                str_val = ""
                            elif isinstance(p, (float, np.floating)):
                                val = round(float(p), 5)
                                str_val = f"{float(p):.6g}"
                            else:
                                val = str(p)
                                str_val = str(p)
                            writer.writerow([nm, smi, str_val])
                            rows.append({"index": i, "name": nm, "smiles": smi, "prediction": val})

                    res = {
                        "ok": True,
                        "engine": "windows",
                        "elapsed_sec": round(elapsed, 2),
                        "output_csv_name": out_csv.name,
                        "rows": rows,
                    }
                    append_job_log(job_id, f"预测完成：耗时 {elapsed:.2f}s，已导出 {out_csv.name}")

                _jobs[job_id]["result"] = res
                _jobs[job_id]["status"] = "done"
            except Exception as exc:
                append_job_log(job_id, f"预测失败：{exc}")
                _jobs[job_id]["error"] = str(exc)
                _jobs[job_id]["status"] = "error"

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    event = _cancel_events.get(job_id)
    if event is None:
        if job["status"] in ("done", "error", "cancelled"):
            return {"ok": True, "status": job["status"]}
        raise HTTPException(status_code=409, detail="该类型任务不支持取消")
    event.set()
    if job["status"] == "queued":
        # Still waiting for the job lock: the worker will see the event and exit without running.
        _mark_job_cancelled(job_id)
        append_job_log(job_id, "任务在排队时被取消")
    else:
        append_job_log(job_id, "已请求取消，正在终止子进程…")
    return {"ok": True, "status": job["status"]}


@app.post("/api/scaffold")
def split_scaffolds(req: ScaffoldRequest):
    if not req.smiles:
        raise HTTPException(status_code=400, detail="请至少输入一个 SMILES")
    names = req.names or [f"Mol_{i + 1}" for i in range(len(req.smiles))]
    if len(names) != len(req.smiles):
        names = [f"Mol_{i + 1}" for i in range(len(req.smiles))]

    try:
        groups = scaffold_groups(req.smiles, scaffold=req.scaffold_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"SMILES 解析失败：{exc}") from exc

    scaffolds, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts)
    sorted_scaffolds = [(str(scaffolds[i]), int(counts[i])) for i in order]

    n_unique = len(sorted_scaffolds)
    assignments = [""] * len(req.smiles)
    if req.split_mode == "kfold":
        if n_unique < req.n_splits:
            raise HTTPException(
                status_code=400,
                detail=f"独特骨架数 ({n_unique}) 少于折数 ({req.n_splits})，请减少折数",
            )
        splitter = GroupKFold(n_splits=req.n_splits)
        for fold_idx, (_, test_idx) in enumerate(splitter.split(req.smiles, groups=groups)):
            for idx in test_idx:
                assignments[idx] = f"Fold {fold_idx + 1}"
    else:
        if n_unique < 2:
            raise HTTPException(status_code=400, detail="独特骨架数少于 2，无法划分训练/测试集")
        splitter = GroupShuffleSplit(n_splits=1, test_size=req.test_size, random_state=42)
        train_idx, test_idx = next(splitter.split(req.smiles, groups=groups))
        for idx in train_idx:
            assignments[idx] = "Train"
        for idx in test_idx:
            assignments[idx] = "Test"

    top_scaffolds = []
    for scaf, cnt in sorted_scaffolds[:16]:
        if scaf == "":
            svg = None
            label = "无环分子 (Acyclic)"
        else:
            m = Chem.MolFromSmiles(scaf)
            svg = mol_to_svg(m, width=170, height=110) if m is not None else None
            label = scaf
        top_scaffolds.append({"scaffold": scaf, "label": label, "count": cnt, "svg": svg})

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_csv = OUTPUTS_DIR / f"scaffold_{req.scaffold_type}_{ts}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "smiles", "scaffold", "split"])
        for nm, smi, scaf, split_val in zip(names, req.smiles, groups, assignments, strict=True):
            writer.writerow([nm, smi, str(scaf), split_val])

    max_cluster_pct = round(100.0 * sorted_scaffolds[0][1] / len(req.smiles), 1)
    return {
        "total_molecules": len(req.smiles),
        "unique_scaffolds": n_unique,
        "max_cluster_count": sorted_scaffolds[0][1],
        "max_cluster_pct": max_cluster_pct,
        "output_csv_name": out_csv.name,
        "top_scaffolds": top_scaffolds,
        "rows": [
            {
                "index": i,
                "name": names[i],
                "smiles": req.smiles[i],
                "scaffold": str(groups[i]) if groups[i] else "(Acyclic)",
                "split": assignments[i],
            }
            for i in range(len(req.smiles))
        ],
    }


@app.get("/api/download/{folder}/{filename}")
def download_file(folder: str, filename: str):
    if folder not in ("outputs", "models"):
        raise HTTPException(status_code=400, detail="非法目录")
    base = (OUTPUTS_DIR if folder == "outputs" else MODELS_DIR).resolve()
    target = (base / filename).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    return FileResponse(path=str(target), filename=target.name)


@app.post("/api/open-folder")
def open_folder(req: OpenFolderRequest):
    target = OUTPUTS_DIR if req.folder == "outputs" else MODELS_DIR if req.folder == "models" else WORKSPACE_DIR
    if IS_WINDOWS:
        os.startfile(str(target))  # noqa: S606 (Windows-only API, guarded above)
    elif IS_MACOS:
        subprocess.run(["open", str(target)], check=False)
    else:
        subprocess.run(["xdg-open", str(target)], check=False)
    return {"ok": True, "path": str(target)}


@app.post("/api/unload")
def unload_gpu():
    was_loaded = unload_windows_model()
    return {"ok": True, "was_loaded": was_loaded, "gpu": get_gpu_info()}


@app.post("/api/shutdown")
def shutdown_server():
    unload_windows_model()

    def _delayed_exit():
        time.sleep(0.4)
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return {"ok": True}


# ---------------------------------------------------------------------------
# EGMOF Integration Endpoints (Direction 1 + Direction 2)
# ---------------------------------------------------------------------------


@app.get("/api/egmof/status")
def egmof_status():
    return detect_egmof_environment(WORKSPACE_DIR, probe_binary=True)


@app.post("/api/egmof/config")
def egmof_update_config(req: EgmofConfigRequest):
    cfg = req.model_dump()
    errors = validate_egmof_config(cfg)
    if errors:
        raise HTTPException(status_code=400, detail="；".join(f"{k}: {v}" for k, v in errors.items()))
    save_egmof_config(WORKSPACE_DIR, cfg)
    return detect_egmof_environment(WORKSPACE_DIR, probe_binary=True)


@app.get("/api/egmof/demo")
def egmof_demo():
    return {"mofs": DEMO_EGMOF_MOFS}


@app.post("/api/egmof/parse-mof-csv")
async def egmof_parse_mof_csv(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="上传文件为空")
    mofs = parse_egmof_csv(text)
    if not mofs:
        raise HTTPException(status_code=400, detail="未能从文件中解析出任何 MOF 序列")
    return {"row_count": len(mofs), "mofs": mofs}


@app.post("/api/egmof/extract-linkers")
def egmof_extract_linkers(req: EgmofExtractRequest):
    if not req.mofs:
        raise HTTPException(status_code=400, detail="请至少提供一个 MOF 序列")
    if req.capping_mode not in CAPPING_MODES:
        raise HTTPException(status_code=400, detail=f"capping_mode 必须为 {', '.join(CAPPING_MODES)}")

    try:
        extracted = extract_organic_linkers(
            req.mofs,
            capping_mode=req.capping_mode,
            deduplicate=req.deduplicate,
            inspect_fn=inspect_single_molecule,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    csv_name = None
    if req.save_csv and extracted["linkers"]:
        out_csv = OUTPUTS_DIR / f"egmof_linkers_{req.capping_mode}_{_egmof_output_stamp()}.csv"
        _write_egmof_linkers_csv(extracted["linkers"], out_csv)
        csv_name = out_csv.name

    return {
        "ok": True,
        "output_linkers_csv_name": csv_name,
        **extracted,
    }


@app.post("/api/egmof/generate")
def egmof_start_generate(req: EgmofGenerateRequest):
    if req.sampler not in ("ddim", "ddpm"):
        raise HTTPException(status_code=400, detail="sampler 必须为 ddim 或 ddpm")
    if req.device not in ("auto", "cpu", "dml"):
        raise HTTPException(status_code=400, detail="device 必须为 auto、cpu 或 dml")
    if req.capping_mode not in CAPPING_MODES:
        raise HTTPException(status_code=400, detail=f"capping_mode 必须为 {', '.join(CAPPING_MODES)}")

    env_info = detect_egmof_environment(WORKSPACE_DIR, probe_binary=False)
    if not env_info["binary_found"] or not env_info["binary_path"]:
        raise HTTPException(
            status_code=400,
            detail="未检测到 egmof-rs 可执行文件，请在面板上方配置 egmof-rs 路径（或先使用示例/导入模式）",
        )
    if not env_info["models_ready"] or not env_info["models_dir"]:
        missing = ", ".join(env_info["missing_model_files"])
        raise HTTPException(
            status_code=400,
            detail=f"EGMOF ONNX 模型目录不完整（缺少: {missing}），请配置 models 目录",
        )

    job_id, cancel_event = _new_cancellable_job("egmof_generate")
    stamp = _egmof_output_stamp(job_id)
    mof_csv = OUTPUTS_DIR / f"egmof_mofs_{stamp}.csv"
    linkers_csv = OUTPUTS_DIR / f"egmof_linkers_{req.capping_mode}_{stamp}.csv"
    cmd = build_egmof_rs_command(
        env_info["binary_path"],
        env_info["models_dir"],
        mof_csv,
        target=req.target,
        num_samples=req.num_samples,
        sampler=req.sampler,
        steps=req.steps,
        topk=req.topk,
        temperature=req.temperature,
        max_len=req.max_len,
        wmse_target=req.wmse_target,
        device=req.device,
        seed=req.seed,
    )

    def worker():
        with _job_lock:
            if cancel_event.is_set():
                _cancel_events.pop(job_id, None)
                return
            _jobs[job_id]["status"] = "running"
            try:
                if unload_windows_model():
                    append_job_log(job_id, "已卸载本机 ZAO 模型并释放 GPU/MPS 显存，为 egmof-rs 腾出计算资源")
                append_job_log(job_id, f"启动 egmof-rs（超时 {req.timeout_sec} s）: {' '.join(cmd)}")

                stdout_lines: list[str] = []

                def on_line(line: str) -> None:
                    stdout_lines.append(line)
                    _jobs[job_id]["logs"].append(line)

                t0 = time.perf_counter()
                rc = run_streaming_process(
                    cmd, timeout_sec=req.timeout_sec, on_line=on_line, cancel_event=cancel_event
                )
                elapsed = time.perf_counter() - t0
                if rc != 0:
                    raise RuntimeError(f"egmof-rs 退出码 {rc}")

                mofs = parse_egmof_csv(mof_csv) if mof_csv.is_file() else []
                metrics = parse_egmof_stdout_metrics("\n".join(stdout_lines))
                metrics.setdefault("wall_sec", round(elapsed, 2))
                extracted = extract_organic_linkers(
                    mofs,
                    capping_mode=req.capping_mode,
                    deduplicate=req.deduplicate,
                    inspect_fn=inspect_single_molecule,
                )
                linkers_csv_name = None
                if extracted["linkers"]:
                    _write_egmof_linkers_csv(extracted["linkers"], linkers_csv)
                    linkers_csv_name = linkers_csv.name

                append_job_log(
                    job_id,
                    f"完成：有效 MOF {len(mofs)} 个，提取独特有机配体 {extracted['summary']['unique_linkers']} 个（通过 ZAO 校验 {extracted['summary']['zao_eligible_count']} 个）",
                )
                _jobs[job_id]["result"] = {
                    "ok": True,
                    "metrics": metrics,
                    "mofs_count": len(mofs),
                    "mof_csv_name": mof_csv.name if mof_csv.is_file() else None,
                    "output_linkers_csv_name": linkers_csv_name,
                    "raw_mofs": mofs,
                    **extracted,
                }
                _jobs[job_id]["status"] = "done"
            except ProcessCancelled as exc:
                append_job_log(job_id, str(exc))
                _mark_job_cancelled(job_id)
            except Exception as exc:
                append_job_log(job_id, f"egmof-rs 任务失败：{exc}")
                _jobs[job_id]["error"] = str(exc)
                _jobs[job_id]["status"] = "error"
            finally:
                _cancel_events.pop(job_id, None)

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/egmof/build-cif")
def egmof_build_cif(req: EgmofBuildCifRequest):
    if not req.mof_names:
        raise HTTPException(status_code=400, detail="请至少选择一个 MOF")
    if req.opt_engine not in ("mmff", "uff", "xtb"):
        raise HTTPException(status_code=400, detail="opt_engine 必须为 mmff、uff 或 xtb")
    if any(len(name) > MAX_EGMOF_NAME_LEN for name in req.mof_names):
        raise HTTPException(status_code=400, detail=f"MOF 序列长度不能超过 {MAX_EGMOF_NAME_LEN} 个字符")

    env_info = detect_egmof_environment(WORKSPACE_DIR, probe_binary=False)
    if not env_info["cif_builder_ready"]:
        raise HTTPException(
            status_code=400,
            detail="未配置独立的 EGMOF Python 环境与仓库路径，无法执行 .cif 晶体组装",
        )

    job_id, cancel_event = _new_cancellable_job("egmof_build_cif")
    zip_path = OUTPUTS_DIR / f"egmof_cifs_{_egmof_output_stamp(job_id)}.zip"

    def worker():
        with _job_lock:
            if cancel_event.is_set():
                _cancel_events.pop(job_id, None)
                return
            _jobs[job_id]["status"] = "running"
            try:
                append_job_log(job_id, f"在隔离 EGMOF 环境中组装 {len(req.mof_names)} 个 MOF 晶体 (opt={req.opt_engine})…")
                res = run_isolated_cif_build(
                    env_info["egmof_python_bin"],
                    env_info["egmof_repo_dir"],
                    req.mof_names,
                    zip_path,
                    opt_engine=req.opt_engine,
                    log_cb=lambda line: _jobs[job_id]["logs"].append(line),
                    timeout_sec=req.timeout_sec,
                    cancel_event=cancel_event,
                )
                append_job_log(
                    job_id,
                    f"CIF 组装完成：成功 {res['success_count']}/{res['requested_count']}，打包为 {res['zip_filename']}",
                )
                _jobs[job_id]["result"] = res
                _jobs[job_id]["status"] = "done"
            except ProcessCancelled as exc:
                append_job_log(job_id, str(exc))
                _mark_job_cancelled(job_id)
            except Exception as exc:
                append_job_log(job_id, f"CIF 组装失败：{exc}")
                _jobs[job_id]["error"] = str(exc)
                _jobs[job_id]["status"] = "error"
            finally:
                _cancel_events.pop(job_id, None)

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id}
