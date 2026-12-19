"""Document versioning metadata (effective_date, superseded_by) and default 'only_current' filtering (Mission 3 Block 4)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"

# Known multi-edition document families in corpus/manifest.csv where a newer active edition supersedes an older one.
# Derived explicitly from corpus/manifest.csv titles & version_note years (e.g., 2021 vs 2024 National Anti-Corruption Report).
KNOWN_SUPERSEDED_MAP: Dict[str, str] = {
    "antikor_national_report_2021_ru": "antikor_national_report_2024_ru",
}


def extract_effective_date(doc_id: str, version_note: str = "", title: str = "") -> str:
    """Infer an ISO-like effective date (YYYY-MM-DD or YYYY) from version_note, title, or doc_id."""
    blob = f"{version_note or ''} {title or ''} {doc_id or ''}"
    # DD.MM.YYYY
    m = re.search(r"\b(\d{2})\.(\d{2})\.(20\d{2})\b", blob)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    # YYYY-MM-DD
    m = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", blob)
    if m:
        return m.group(1)
    # Year range like 2022-2026 -> start year
    m = re.search(r"\b(20\d{2})\s*[–-]\s*(20\d{2})\b", blob)
    if m:
        return m.group(1)
    # Standalone 4-digit year (take latest if multiple)
    years = re.findall(r"\b(20[12]\d)\b", blob)
    if years:
        return max(years)
    return ""


def load_version_metadata(manifest_path: Path | None = None) -> Dict[str, Dict[str, str]]:
    """Return {doc_id: {effective_date, superseded_by, is_current}} for all active docs."""
    p = manifest_path or MANIFEST_PATH
    meta: Dict[str, Dict[str, str]] = {}
    if not p.exists():
        return meta
    with p.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("status") != "active":
                continue
            did = row["doc_id"]
            eff = (row.get("effective_date") or "").strip() or extract_effective_date(
                did, row.get("version_note", ""), row.get("title", "")
            )
            sup = (row.get("superseded_by") or "").strip() or KNOWN_SUPERSEDED_MAP.get(did, "")
            meta[did] = {
                "effective_date": eff,
                "superseded_by": sup,
                "is_current": "false" if sup else "true",
            }
    return meta


def get_superseded_doc_ids(manifest_path: Path | None = None) -> Set[str]:
    meta = load_version_metadata(manifest_path)
    return {did for did, m in meta.items() if m.get("superseded_by")}


def filter_current_hits(
    hits: List[Dict[str, Any]],
    only_current: bool = True,
    superseded_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Filter out chunks from superseded document editions when only_current=True (default)."""
    if not only_current:
        return hits
    sup = superseded_ids if superseded_ids is not None else get_superseded_doc_ids()
    if not sup:
        return hits
    return [h for h in hits if h.get("doc_id") not in sup]
