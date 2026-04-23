from __future__ import annotations

import logging
import os
from typing import Optional

from elasticsearch import Elasticsearch

from src.common.config import load_yaml

logger = logging.getLogger(__name__)


def get_es_client() -> Elasticsearch:
    # 从统一配置读取 ES 连接参数，便于环境切换和后续扩展。
    cfg = load_yaml("config/es.yaml")
    url = os.getenv("ES_URL", cfg["es"]["url"])
    timeout = cfg["es"].get("request_timeout", 30)
    username = os.getenv("ES_USERNAME")
    password = os.getenv("ES_PASSWORD")
    api_key = os.getenv("ES_API_KEY")
    verify_certs = os.getenv("ES_VERIFY_CERTS", "true").lower() not in {"0", "false", "no"}
    ca_certs = os.getenv("ES_CA_CERTS")

    kwargs = {"request_timeout": timeout, "verify_certs": verify_certs}
    if ca_certs:
        kwargs["ca_certs"] = ca_certs
    if api_key:
        kwargs["api_key"] = api_key
        logger.info("初始化 ES 客户端: url=%s timeout=%s auth=api_key verify_certs=%s", url, timeout, verify_certs)
    elif username and password:
        kwargs["basic_auth"] = (username, password)
        logger.info("初始化 ES 客户端: url=%s timeout=%s auth=basic verify_certs=%s", url, timeout, verify_certs)
    else:
        logger.info("初始化 ES 客户端: url=%s timeout=%s auth=none verify_certs=%s", url, timeout, verify_certs)

    return Elasticsearch(url, **kwargs)


def get_index_name() -> str:
    # 索引名集中配置，避免业务代码里散落硬编码。
    cfg = load_yaml("config/es.yaml")
    index = os.getenv("ES_INDEX", cfg["es"]["index"])
    logger.info("当前索引名: %s", index)
    return index


def build_es_diagnosis_hint(exc: Optional[Exception] = None) -> str:
    """根据当前环境变量生成 ES 连接排查建议（中文）。"""
    url = os.getenv("ES_URL", "")
    username = os.getenv("ES_USERNAME")
    password = os.getenv("ES_PASSWORD")
    verify_certs = os.getenv("ES_VERIFY_CERTS", "true").lower() not in {"0", "false", "no"}
    err = str(exc or "")

    hints = []
    if url.startswith("http://"):
        hints.append("检测到 ES_URL 使用 http://，若 ES 开启安全模式应改为 https://localhost:9200。")
    if not username or not password:
        hints.append("检测到未配置 ES_USERNAME/ES_PASSWORD，若 ES 开启认证请补充账号密码。")
    if "CERTIFICATE_VERIFY_FAILED" in err and verify_certs:
        hints.append("检测到证书校验失败，可在本地调试时设置 ES_VERIFY_CERTS=false。")
    if "missing authentication credentials" in err:
        hints.append("检测到缺少认证信息，请设置 ES_USERNAME/ES_PASSWORD 或 ES_API_KEY。")
    if not hints:
        hints.append("请检查 ES_URL、认证信息与证书配置是否与 ES 实际启动参数一致。")

    hints.append(
        "推荐本地配置示例：ES_URL=https://localhost:9200, ES_USERNAME=elastic, ES_PASSWORD=<pwd>, ES_VERIFY_CERTS=false"
    )
    return " ".join(hints)
