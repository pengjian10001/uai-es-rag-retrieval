from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from src.ingest.embedder import encode_texts
from src.common.logging_utils import setup_logging
from src.retrieval.pipeline import retrieve


@dataclass
class EvalCase:
    query: str
    keywords: List[str]


def _hit_at_k(contents: List[str], keywords: List[str], k: int) -> bool:
    """判断前 k 条结果中是否包含任一关键词。"""
    for content in contents[:k]:
        for kw in keywords:
            if kw in content:
                return True
    return False


def _fmt_ratio(num: int, den: int) -> str:
    if den == 0:
        return "0/0 (0.0%)"
    pct = (num / den) * 100
    return f"{num}/{den} ({pct:.1f}%)"


def _semantic_hit_at_k(query: str, contents: List[str], k: int, model_name: str, threshold: float) -> bool:
    """判断前 k 条结果中是否存在语义相似度超过阈值的文本。"""
    if not contents[:k]:
        return False
    vectors = encode_texts([query] + contents[:k], model_name=model_name, batch_size=max(1, k + 1))
    q = np.array(vectors[0], dtype=np.float32)
    for vec in vectors[1:]:
        d = np.array(vec, dtype=np.float32)
        score = float(np.dot(q, d))
        if score >= threshold:
            return True
    return False


def main() -> None:
    # 初始化日志，便于排查评测过程中的检索问题。
    setup_logging()
    model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
    semantic_threshold = float(os.getenv("EVAL_SEMANTIC_THRESHOLD", "0.55"))
    index_name = os.getenv("EVAL_INDEX", "kb_alibaba_java_manual")

    # 小样本评测集：用于演示链路质量，不代表生产正式评测。
    cases = [
        EvalCase("equals 比较时应避免什么写法", ["equals", "NullPointerException", "Objects.equals"]),
        EvalCase("线程池创建有哪些推荐方式", ["线程池", "Executors", "ThreadPoolExecutor"]),
        EvalCase("命名规范中常量和类名有什么要求", ["常量", "类名", "命名", "驼峰"]),
    ]

    rows: List[Tuple[str, bool, bool, bool, bool, bool, bool, int]] = []
    strict_top1 = 0
    strict_top2 = 0
    soft_top1 = 0
    soft_top2 = 0
    hybrid_top1 = 0
    hybrid_top2 = 0

    for c in cases:
        res = retrieve(c.query, model_name=model_name, index_name=index_name)
        contents = [x.content for x in res]
        # 严格通道：关键词命中
        kw1 = _hit_at_k(contents, c.keywords, 1)
        kw2 = _hit_at_k(contents, c.keywords, 2)
        # 宽松通道：语义相似度命中
        sem1 = _semantic_hit_at_k(c.query, contents, 1, model_name, semantic_threshold)
        sem2 = _semantic_hit_at_k(c.query, contents, 2, model_name, semantic_threshold)
        # 融合判定：关键词或语义任一命中即判为命中
        hy1 = kw1 or sem1
        hy2 = kw2 or sem2

        strict_top1 += int(kw1)
        strict_top2 += int(kw2)
        soft_top1 += int(sem1)
        soft_top2 += int(sem2)
        hybrid_top1 += int(hy1)
        hybrid_top2 += int(hy2)
        rows.append((c.query, kw1, kw2, sem1, sem2, hy1, hy2, len(res)))

    print("=== 示例评测结果（自动）===")
    print(f"评测索引: {index_name}")
    print(f"语义阈值: {semantic_threshold:.2f}")
    print("| 查询 | 关键词Top1 | 关键词Top2 | 语义Top1 | 语义Top2 | 融合Top1 | 融合Top2 | 返回条数 |")
    print("|---|---|---|---|---|---|---|---|")
    for q, kw1, kw2, sem1, sem2, hy1, hy2, n in rows:
        print(
            f"| {q} | {'是' if kw1 else '否'} | {'是' if kw2 else '否'} | "
            f"{'是' if sem1 else '否'} | {'是' if sem2 else '否'} | "
            f"{'是' if hy1 else '否'} | {'是' if hy2 else '否'} | {n} |"
        )

    print()
    print("=== 汇总指标 ===")
    print(f"关键词 Top1 命中率: {_fmt_ratio(strict_top1, len(cases))}")
    print(f"关键词 Top2 命中率: {_fmt_ratio(strict_top2, len(cases))}")
    print(f"语义   Top1 命中率: {_fmt_ratio(soft_top1, len(cases))}")
    print(f"语义   Top2 命中率: {_fmt_ratio(soft_top2, len(cases))}")
    print(f"融合   Top1 命中率: {_fmt_ratio(hybrid_top1, len(cases))}")
    print(f"融合   Top2 命中率: {_fmt_ratio(hybrid_top2, len(cases))}")
    print("说明：该评测为示例小样本，建议后续扩展到 50~100 条真实问答集。")


if __name__ == "__main__":
    main()
