from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

from src.common.config import ROOT

logger = logging.getLogger(__name__)

REGISTRY_PATH = ROOT / "config" / "index_registry.json"


def _read_registry() -> List[str]:
    if not REGISTRY_PATH.exists():
        return []
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data if str(x).strip()]
    except Exception as exc:
        logger.warning("读取索引注册表失败，将返回空列表: %s", exc)
    return []


def _write_registry(indices: List[str]) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(sorted(set(indices)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def register_index(index_name: str) -> None:
    name = index_name.strip()
    if not name:
        return
    indices = _read_registry()
    if name in indices:
        return
    indices.append(name)
    _write_registry(indices)
    logger.info("索引已注册到本地注册表: %s", name)


def get_registered_indices(default_index: str) -> List[str]:
    indices = _read_registry()
    if not indices:
        # 首次使用时，至少返回默认索引，保证流程可用。
        return [default_index]
    return indices
