"""Reproducible run tracking, manifests, event logs, and atomic cache storage."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .config import ExperimentConfig
from .data import write_jsonl_atomic


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_run_id(run_name: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{run_name}_{stamp}_{secrets.token_hex(3)}"


def atomic_write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment() -> dict[str, Any]:
    packages = ["numpy", "scipy", "PyYAML", "sentence-transformers", "transformers", "torch", "datasets", "rank-bm25"]
    git_commit = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path.cwd(),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0:
            git_commit = result.stdout.strip()
    except Exception:
        git_commit = None
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "git_commit": git_commit,
        "packages": {name: _package_version(name) for name in packages},
    }


class JsonCache:
    """Atomic JSON file cache keyed by SHA-256 of a canonical JSON payload."""

    def __init__(self, root: str | Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _digest(payload: Any) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, namespace: str, key: Any) -> Path:
        digest = self._digest(key)
        return self.root / namespace / digest[:2] / f"{digest}.json"

    def get(self, namespace: str, key: Any) -> Any:
        if not self.enabled:
            return None
        path = self._path(namespace, key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, namespace: str, key: Any, value: Any) -> None:
        if not self.enabled:
            return
        atomic_write_json(self._path(namespace, key), value)

    def count(self, namespace: str) -> int:
        directory = self.root / namespace
        if not directory.exists():
            return 0
        return sum(1 for _ in directory.glob("*/*.json"))


class RunTracker:
    def __init__(
        self,
        results_root: str | Path,
        logs_root: str | Path,
        run_id: str,
        config: ExperimentConfig,
        data_meta: dict[str, Any],
        command: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.result_dir = Path(results_root) / run_id
        self.log_dir = Path(logs_root) / run_id
        self.events_path = self.log_dir / "events.jsonl"
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.created_at = utc_now()
        self.manifest = {
            "run_id": run_id,
            "run_name": config.run.run_name,
            "created_at_utc": self.created_at,
            "command": command,
            "seed": config.run.seed,
            "systems": config.systems,
            "config_hash": config.config_hash(),
            "config": config.to_dict(),
            "data": data_meta,
            "environment": collect_environment(),
            "paths": {
                "results": str(self.result_dir),
                "logs": str(self.log_dir),
                "cache": config.run.cache_dir,
            },
        }
        atomic_write_json(self.result_dir / "config.resolved.json", config.to_dict())
        atomic_write_json(self.result_dir / "manifest.json", self.manifest)
        self.record_event("run_started", run_id=run_id, config_hash=self.manifest["config_hash"])

    def system_dir(self, system: str) -> Path:
        path = self.result_dir / system
        path.mkdir(parents=True, exist_ok=True)
        return path

    def record_event(self, event_type: str, **fields: Any) -> None:
        event = {"timestamp_utc": utc_now(), "event": event_type, **fields}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    def write_json(self, relative_path: str, payload: Any) -> None:
        atomic_write_json(self.result_dir / relative_path, payload)

    def write_jsonl(self, relative_path: str, records: Iterable[dict[str, Any]]) -> None:
        write_jsonl_atomic(self.result_dir / relative_path, records)

    def finish(self, summary: dict[str, Any]) -> None:
        finished = dict(self.manifest)
        finished["finished_at_utc"] = utc_now()
        finished["summary_systems"] = sorted(summary.keys())
        atomic_write_json(self.result_dir / "manifest.json", finished)
        self.record_event("run_finished", systems=sorted(summary.keys()))
