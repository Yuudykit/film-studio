"""Persistent Shared Asset Library store shared across Film, H3, and Image Studios."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import threading
import uuid
from typing import Any

from .models import LibraryAsset

_ALLOWED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_VALID_CATEGORIES = {"character", "scene", "style", "prop", "other"}


class LibraryStore:
    """Thread-safe file-backed catalog for reusable visual reference assets."""

    def __init__(self, library_dir: Path) -> None:
        self.library_dir = Path(library_dir).resolve()
        self.files_dir = self.library_dir / "files"
        self.index_path = self.library_dir / "index.json"
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _read_index(self) -> list[LibraryAsset]:
        if not self.index_path.is_file():
            return []
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        return [LibraryAsset.model_validate(item) for item in raw]

    def _write_index(self, items: list[LibraryAsset]) -> None:
        self.library_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_name(f".index.{uuid.uuid4().hex[:8]}.tmp")
        payload = [item.model_dump() for item in items]
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.index_path)

    @staticmethod
    def _clean_category(category: str) -> str:
        c = (category or "").strip().lower()
        return c if c in _VALID_CATEGORIES else "other"

    @staticmethod
    def _clean_tags(tags: list[str] | str | None) -> list[str]:
        if tags is None:
            return []
        if isinstance(tags, str):
            raw = [t.strip() for t in re.split(r"[,，\s]+", tags) if t.strip()]
        else:
            raw = [str(t).strip() for t in tags if str(t).strip()]
        seen: set[str] = set()
        out: list[str] = []
        for t in raw:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def _target_filename(self, asset_id: str, orig_name: str) -> str:
        suffix = Path(orig_name or "asset.png").suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            suffix = ".png"
        stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(orig_name or "asset").stem).strip("_-") or "asset"
        return f"{asset_id}_{stem[:32]}{suffix}"

    def list_assets(self, category: str | None = None, query: str | None = None) -> list[LibraryAsset]:
        with self._lock:
            items = self._read_index()
        items.sort(key=lambda a: a.created_at, reverse=True)
        cat = (category or "").strip().lower()
        if cat and cat != "all":
            items = [a for a in items if a.category == cat]
        q = (query or "").strip().lower()
        if q:
            items = [
                a
                for a in items
                if q in a.name.lower()
                or q in a.description.lower()
                or q in a.prompt.lower()
                or any(q in t.lower() for t in a.tags)
            ]
        return items

    def get_asset(self, asset_id: str) -> LibraryAsset:
        with self._lock:
            for item in self._read_index():
                if item.asset_id == asset_id:
                    return item
        raise FileNotFoundError(f"Library asset '{asset_id}' not found.")

    def resolve_file(self, asset_id: str) -> Path:
        item = self.get_asset(asset_id)
        target = (self.files_dir / Path(item.filename).name).resolve()
        if not target.is_relative_to(self.files_dir) or not target.is_file():
            raise FileNotFoundError(f"Library asset file missing for '{asset_id}'.")
        return target

    def add_from_bytes(
        self,
        *,
        name: str,
        filename: str,
        data: bytes,
        category: str = "character",
        description: str = "",
        prompt: str = "",
        tags: list[str] | str | None = None,
        source_kind: str = "upload",
    ) -> LibraryAsset:
        if not data:
            raise ValueError("Uploaded image data cannot be empty.")
        asset_id = f"lib_{uuid.uuid4().hex[:10]}"
        stored_name = self._target_filename(asset_id, filename)
        dest = (self.files_dir / stored_name).resolve()
        dest.write_bytes(data)

        asset = LibraryAsset(
            asset_id=asset_id,
            name=name.strip() or Path(filename).stem or asset_id,
            category=self._clean_category(category),  # type: ignore[arg-type]
            tags=self._clean_tags(tags),
            description=description.strip(),
            prompt=prompt.strip(),
            file_path=str(dest),
            filename=stored_name,
            source_kind=source_kind.strip() or "upload",
        )
        with self._lock:
            items = self._read_index()
            items.append(asset)
            self._write_index(items)
        return asset

    def add_from_file(
        self,
        *,
        src_path: Path,
        name: str = "",
        category: str = "character",
        description: str = "",
        prompt: str = "",
        tags: list[str] | str | None = None,
        source_kind: str = "project_asset",
    ) -> LibraryAsset:
        src = Path(src_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Source image file not found: {src}")
        asset_id = f"lib_{uuid.uuid4().hex[:10]}"
        stored_name = self._target_filename(asset_id, src.name)
        dest = (self.files_dir / stored_name).resolve()
        shutil.copy2(src, dest)

        asset = LibraryAsset(
            asset_id=asset_id,
            name=name.strip() or src.stem or asset_id,
            category=self._clean_category(category),  # type: ignore[arg-type]
            tags=self._clean_tags(tags),
            description=description.strip(),
            prompt=prompt.strip(),
            file_path=str(dest),
            filename=stored_name,
            source_kind=source_kind.strip() or "project_asset",
        )
        with self._lock:
            items = self._read_index()
            items.append(asset)
            self._write_index(items)
        return asset

    def update_asset(
        self,
        asset_id: str,
        *,
        name: str | None = None,
        category: str | None = None,
        description: str | None = None,
        prompt: str | None = None,
        tags: list[str] | str | None = None,
    ) -> LibraryAsset:
        with self._lock:
            items = self._read_index()
            target = next((a for a in items if a.asset_id == asset_id), None)
            if target is None:
                raise FileNotFoundError(f"Library asset '{asset_id}' not found.")
            if name is not None:
                cleaned = name.strip()
                if cleaned:
                    target.name = cleaned
            if category is not None:
                target.category = self._clean_category(category)  # type: ignore[assignment]
            if description is not None:
                target.description = description.strip()
            if prompt is not None:
                target.prompt = prompt.strip()
            if tags is not None:
                target.tags = self._clean_tags(tags)
            self._write_index(items)
            return target

    def delete_asset(self, asset_id: str) -> None:
        with self._lock:
            items = self._read_index()
            target = next((a for a in items if a.asset_id == asset_id), None)
            if target is None:
                raise FileNotFoundError(f"Library asset '{asset_id}' not found.")
            remaining = [a for a in items if a.asset_id != asset_id]
            self._write_index(remaining)
            file_target = (self.files_dir / Path(target.filename).name).resolve()
            if file_target.is_relative_to(self.files_dir) and file_target.is_file():
                file_target.unlink(missing_ok=True)
