from __future__ import annotations

import os
from pathlib import Path

from src.common.config import ROOT


def load_local_env_file(filename: str = ".env") -> None:
    """
    从工程根目录加载 .env 到进程环境变量。
    说明：
    - 仅在变量尚未设置时注入，避免覆盖用户已 export 的值。
    - 支持 KEY=VALUE 的简单格式，忽略空行与注释行。
    """
    env_path = ROOT / filename
    if not env_path.exists():
        return

    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if key not in os.environ:
            os.environ[key] = value
