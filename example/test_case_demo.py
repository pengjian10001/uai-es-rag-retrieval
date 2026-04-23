from __future__ import annotations

import os
import sys
from typing import List

from src.common.logging_utils import setup_logging
from src.retrieval.pipeline import retrieve


def _contains_any(texts: List[str], keywords: List[str], topk: int) -> bool:
    """检查前 topk 条结果中是否包含任一关键词。"""
    for t in texts[:topk]:
        for kw in keywords:
            if kw in t:
                return True
    return False


def main() -> int:
    # 初始化日志，便于定位测试失败原因。
    setup_logging()
    model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
    index_name = os.getenv("EVAL_INDEX", "kb_alibaba_java_manual")

    # 测试用例：阿里巴巴 Java 开发手册中的 equals 规约。
    query = "equals 比较时应避免什么写法"
    expected_keywords = ["equals", "NullPointerException", "Objects.equals", "常量"]

    results = retrieve(query, model_name=model_name, index_name=index_name)
    contents = [x.content for x in results]

    if not results:
        print("[FAIL] 检索结果为空，测试失败。")
        return 1

    # 优先判定 Top1，若未命中则判定 Top2。
    top1_ok = _contains_any(contents, expected_keywords, 1)
    top2_ok = _contains_any(contents, expected_keywords, 2)

    print("=== 测试用例结果 ===")
    print(f"query: {query}")
    print(f"index: {index_name}")
    print(f"result_count: {len(results)}")
    print(f"top1_hit: {'是' if top1_ok else '否'}")
    print(f"top2_hit: {'是' if top2_ok else '否'}")

    if top1_ok or top2_ok:
        print("[PASS] 测试通过：前两条结果中命中目标语义。")
        return 0

    print("[FAIL] 测试失败：前两条结果未命中目标语义。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
