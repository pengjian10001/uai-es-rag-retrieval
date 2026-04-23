from __future__ import annotations

from functools import lru_cache
import logging
from typing import List

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _model(model_name: str) -> SentenceTransformer:
    # 模型实例做缓存，避免每次查询/入库重复加载导致的高延迟。
    logger.info("加载 embedding 模型: %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


def encode_texts(texts: List[str], model_name: str, batch_size: int = 32) -> List[List[float]]:
    # 向量化统一入口：离线入库和在线检索都走同一编码逻辑。
    logger.info("开始向量编码: count=%s batch_size=%s", len(texts), batch_size)
    model = _model(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        # 归一化后可直接使用余弦相似度，便于和 ES knn 一致。
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    out = [v.tolist() for v in vectors]
    dims = len(out[0]) if out else 0
    logger.info("向量编码完成: count=%s dims=%s", len(out), dims)
    return out
