from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import logging
import yaml


ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def load_yaml(path: str) -> Dict[str, Any]:
    full = ROOT / path
    logger.info("加载配置文件: %s", full)
    with full.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    logger.info("配置加载完成: %s", path)
    return cfg
