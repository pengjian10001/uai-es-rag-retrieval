from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    chunk_id: str
    content: str


def split_text(text: str, size_chars: int, overlap_chars: int) -> List[Chunk]:
    # 先做基础清洗，避免全空白文本进入后续链路。
    clean = text.strip()
    if not clean:
        logger.info("切块跳过: 输入文本为空")
        return []
    chunks: List[Chunk] = []
    # 通过 overlap 控制相邻 chunk 的重叠，降低切分边界导致的信息丢失。
    step = max(1, size_chars - overlap_chars)
    idx = 0
    for start in range(0, len(clean), step):
        # 固定窗口切分，便于和检索 topK 参数配合调优。
        part = clean[start : start + size_chars].strip()
        if not part:
            continue
        chunks.append(Chunk(chunk_id=f"c{idx}", content=part))
        idx += 1
        # 已到末尾时提前结束，避免多余循环。
        if start + size_chars >= len(clean):
            break
    logger.info("切块完成: text_len=%s chunk_count=%s", len(clean), len(chunks))
    return chunks
