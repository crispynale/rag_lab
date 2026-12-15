"""Safe in-memory OpenAI API key loader for rag_lab.

Rules:
  1. Never logs, prints, caches, or writes the key value anywhere.
  2. Checks os.environ["OPENAI_API_KEY"] first.
  3. Falls back to reading ONLY the `OPENAI_API_KEY=` line from the file
     specified by `key_source_file` in gitignored `configs/local_paths.yaml`.
  4. Never reads other variables from that file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PATHS_FILE = ROOT / "configs" / "local_paths.yaml"


def _read_only_openai_key_from_env_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("OPENAI_API_KEY="):
            val = line.split("=", 1)[1].strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1].strip()
            if val and not val.startswith("your_"):
                return val
            return None
    return None


def get_openai_key_with_source() -> Tuple[Optional[str], str]:
    """Return (api_key_or_None, source_description). Never exposes key value in source."""
    env_val = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_val:
        return env_val, "env:OPENAI_API_KEY"

    if LOCAL_PATHS_FILE.exists():
        cfg = yaml.safe_load(LOCAL_PATHS_FILE.read_text(encoding="utf-8")) or {}
        src = str(cfg.get("key_source_file") or "").strip()
        if src:
            src_path = Path(src)
            val = _read_only_openai_key_from_env_file(src_path)
            if val:
                return val, str(src_path)
            return None, str(src_path)

    return None, "not_configured"


def get_openai_key() -> Optional[str]:
    """Return OpenAI API key in memory, or None if unavailable."""
    key, _ = get_openai_key_with_source()
    return key
