from __future__ import annotations

import logging
from typing import Dict, Iterable

from elasticsearch.helpers import bulk

from src.common.es_client import get_es_client, get_index_name

logger = logging.getLogger(__name__)


def index_chunks(records: Iterable[Dict]) -> None:
    # 统一封装 bulk 写入，便于后续替换重试与失败回补逻辑。
    client = get_es_client()
    index = get_index_name()
    logger.info("开始 bulk 写入: index=%s", index)
    actions = ({"_index": index, "_id": r["chunk_uid"], "_source": r} for r in records)
    bulk(client, actions)
    logger.info("bulk 写入完成: index=%s", index)
