"""Small, explicit compound lookups through the pinned Science Skills clients.

Only the chosen database receives the typed name/ID. No shell, browser-supplied
URLs, arbitrary client subcommands, automatic package downloads or batch queries.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

_CLIENTS = Path(__file__).resolve().parents[1] / "integrations" / "science-skills"
_gate = threading.Lock()
_last_request = 0.0


class LookupError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _arguments(source: str, text: str) -> list[str]:
    if source not in {"pubchem", "chembl"} or not re.fullmatch(r"[\w(][\w (),.'+\-]{0,99}", text):
        raise LookupError(400, "Enter a short compound name, PubChem CID or ChEMBL ID.")
    if source == "pubchem":
        if re.fullmatch("[0-9]{1,10}", text):
            return ["query", "--path", f"pug/compound/cid/{text}/property/SMILES,InChIKey/JSON"]
        return ["resolve", "--name", text]
    if re.fullmatch(r"CHEMBL[0-9]{1,10}", text.upper()):
        return ["molecule", "--id", text.upper()]
    return ["molecule", "--search", text, "--limit", "6"]


def _invoke(source: str, args: list[str]) -> dict[str, Any]:
    client = _CLIENTS / f"{source}_api.py"
    command = [sys.executable, "-I", str(client)]
    if importlib.util.find_spec("polite_http") is None:
        uv = shutil.which("uv")
        if not uv:
            raise LookupError(503, "Install polite-http==0.1.5 in the workbench environment.")
        command = [uv, "run", "--offline", "--no-config", "--no-project", "--python", sys.executable,
                   "--with", "polite-http==0.1.5", "python", "-I", str(client)]
    with tempfile.TemporaryDirectory(prefix="zao-lookup-") as tmp:
        output = Path(tmp) / "result.json"
        try:
            proc = subprocess.run([*command, *args, "--output", str(output)], cwd=tmp,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  timeout=25, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode and not output.exists():
                raise LookupError(503, "Check the database connection and install polite-http==0.1.5.")
            if output.stat().st_size > 2_000_000:
                raise LookupError(413, "Try a more specific compound name or ID.")
            data = json.loads(output.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("error") or data.get("status") == "error":
                raise LookupError(502, "Lookup failed. Check the identifier or connection.")
            if source == "pubchem" and isinstance(data.get("properties"), dict) and data["properties"].get("error"):
                raise LookupError(502, "PubChem could not retrieve structures for that name.")
            return data
        except subprocess.TimeoutExpired as exc:
            raise LookupError(504, "Database timed out.") from exc
        except (OSError, ValueError) as exc:
            raise LookupError(502, "Could not read database response.") from exc


def _rows(source: str, query: str, data: dict[str, Any]) -> list[dict[str, str]]:
    results = []
    if source == "pubchem":
        items = ((data.get("properties") or data).get("PropertyTable") or {}).get("Properties", [])
    else:
        items = data.get("molecules", [data])
    for item in items[:6]:
        if source == "pubchem":
            code = str(item.get("CID", ""))
            if not re.fullmatch("[0-9]+", code):
                continue
            name = f"CID {code}" if query.isdecimal() else query
            smiles = item.get("SMILES") or item.get("IsomericSMILES")
            key = item.get("InChIKey")
            url = f"https://pubchem.ncbi.nlm.nih.gov/compound/{code}"
        else:
            code = str(item.get("molecule_chembl_id", ""))
            if not re.fullmatch("CHEMBL[0-9]+", code):
                continue
            name = item.get("pref_name") or code
            info = item.get("molecule_structures") or {}
            smiles = info.get("canonical_smiles")
            key = info.get("standard_inchi_key")
            url = f"https://www.ebi.ac.uk/chembl/explore/compound/{code}"
        if isinstance(smiles, str) and 0 < len(smiles) <= 2048 and smiles.isprintable() and " " not in smiles:
            results.append({"id": code, "name": " ".join(str(name).split())[:200], "smiles": smiles,
                            "inchikey": str(key or "")[:40], "url": url, "source": source})
    return results


def lookup(source: str, query: str) -> list[dict[str, str]]:
    global _last_request
    query = query.strip()
    args = _arguments(source, query)
    if not _gate.acquire(blocking=False):
        raise LookupError(429, "A lookup is already running.")
    try:
        if time.monotonic() - _last_request < 0.6:
            raise LookupError(429, "Wait one second before the next lookup.")
        _last_request = time.monotonic()
        data = _invoke(source, args)
        try:
            return _rows(source, query, data)
        except (TypeError, AttributeError, KeyError) as exc:
            raise LookupError(502, "Unexpected database response.") from exc
    finally:
        _gate.release()
