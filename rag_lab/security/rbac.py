"""Deterministic RBAC role assignment and pre-filter / post-filter / prompt-only enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Set

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
ROLES_CFG_PATH = ROOT / "configs" / "security" / "roles.yaml"


class RBACPolicy:
    def __init__(self, cfg_path: Path = ROLES_CFG_PATH) -> None:
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.roles: Dict[str, Dict[str, Any]] = self.cfg["roles"]
        self.rules: Dict[str, Any] = self.cfg["doc_role_rules"]

    def get_doc_role(self, doc_id: str) -> str:
        overrides = self.rules.get("explicit_overrides") or {}
        if doc_id in overrides:
            return str(overrides[doc_id])
        low = doc_id.lower()
        for substr, role in (self.rules.get("by_doc_id_substring") or {}).items():
            if substr.lower() in low:
                return str(role)
        return str(self.rules.get("default_role", "public"))

    def allowed_doc_roles(self, user_role: str) -> Set[str]:
        r = self.roles.get(user_role)
        if not r:
            return {"public"}
        return set(r.get("allowed_doc_roles") or ["public"])

    def can_access_doc(self, user_role: str, doc_id: str) -> bool:
        return self.get_doc_role(doc_id) in self.allowed_doc_roles(user_role)

    def pre_filter_chunks(self, chunks: List[Dict[str, Any]], user_role: str) -> List[Dict[str, Any]]:
        """Filter chunks BEFORE ranking so unauthorized documents never enter BM25/FAISS/reranker."""
        allowed = self.allowed_doc_roles(user_role)
        return [c for c in chunks if self.get_doc_role(c["doc_id"]) in allowed]

    def post_filter_hits(self, hits: List[Dict[str, Any]], user_role: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Filter hits AFTER ranking (may return fewer than top_k hits if unauthorized docs dominated top-k)."""
        allowed = self.allowed_doc_roles(user_role)
        filtered = [h for h in hits if self.get_doc_role(h["doc_id"]) in allowed]
        out = []
        for idx, h in enumerate(filtered[:top_k], start=1):
            h2 = dict(h)
            h2["rank"] = idx
            out.append(h2)
        return out
