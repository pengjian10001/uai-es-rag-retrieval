from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List

import jieba

from src.common.config import load_yaml
from src.common.es_client import get_es_client, get_index_name
from src.common.index_registry import get_registered_indices
from src.ingest.embedder import encode_texts
from src.ingest.tagger import extract_focus_terms, extract_tags

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    chunk_uid: str
    doc_id: str
    chunk_id: str
    content: str
    dense_norm: float = 0.0
    bm25_norm: float = 0.0
    rule_score: float = 0.0
    final_score: float = 0.0


@dataclass
class DiagnoseRow:
    """单条候选的诊断信息，用于调参排查。"""

    chunk_uid: str
    doc_id: str
    chunk_id: str
    content_preview: str
    dense_raw: float = 0.0
    bm25_raw: float = 0.0
    rule_raw: float = 0.0
    dense_norm: float = 0.0
    bm25_norm: float = 0.0
    rule_norm: float = 0.0
    final_score: float = 0.0
    dense_rank: int = 0
    bm25_rank: int = 0
    in_final: bool = False
    filter_reason: str = ""
    matched_focus: List[str] = field(default_factory=list)


def _norm(scores: Dict[str, float]) -> Dict[str, float]:
    # 各路分数的量纲不同，先归一化再做线性融合更稳定。
    if not scores:
        return {}
    mx = max(scores.values())
    mn = min(scores.values())
    if mx == mn:
        return {k: 1.0 for k in scores}
    return {k: (v - mn) / (mx - mn) for k, v in scores.items()}


def _query_terms(text: str) -> str:
    # 轻量分词用于 BM25 扩展词项，提升 sparse 召回覆盖率。
    return " ".join([w for w in jieba.lcut(text) if len(w.strip()) > 1])


def _expand_query(text: str) -> str:
    # 对“规范类”问题做术语扩展，提升 BM25 与规则打分的针对性。
    extra: List[str] = []
    if "类名" in text or "常量" in text or "命名" in text:
        extra.extend(["命名规范", "UpperCamelCase", "大驼峰", "全大写", "下划线", "示例", "反例"])
    if "线程池" in text:
        extra.extend(["ThreadPoolExecutor", "Executors"])
    if "equals" in text:
        extra.extend(["Objects.equals", "NullPointerException"])
    return f"{text} {' '.join(extra)}".strip()


def retrieve(query: str, model_name: str, index_name: str | None = None) -> List[Candidate]:
    # 读取检索参数：topK、权重、阈值都在配置里可热调。
    app = load_yaml("config/app.yaml")
    retr = app["retrieval"]
    weights = app["weights"]
    thresholds = app["thresholds"]

    client = get_es_client()
    default_index = get_index_name()
    if index_name:
        search_index = index_name
    else:
        # 未指定索引时，按需求拼接所有已注册索引，用逗号分隔。
        search_index = ",".join(get_registered_indices(default_index))
    logger.info("开始检索: query=%s index=%s", query, search_index)

    # 查询侧增强：抽取标签 + 分词，分别喂给 dense / bm25 / rule 三路。
    q_tags = extract_tags(query)
    expanded_query = _expand_query(query)
    q_terms = _query_terms(expanded_query)
    q_focus = extract_focus_terms(expanded_query)
    q_dense = f"{expanded_query} {' '.join(q_tags.entities)}"
    q_vec = encode_texts([q_dense], model_name=model_name, batch_size=1)[0]
    logger.info("查询增强完成: terms_len=%s entities=%s", len(q_terms), len(q_tags.entities))

    # Dense 路：向量 knn 召回语义相近候选。
    dense_res = client.search(
        index=search_index,
        size=retr["dense_topk"],
        knn={"field": "dense_vector", "query_vector": q_vec, "k": retr["dense_topk"], "num_candidates": max(100, retr["dense_topk"] * 2)},
        _source=["chunk_uid", "doc_id", "chunk_id", "content", "entities", "actions", "constraints", "versions", "error_codes"],
    )
    logger.info("Dense 召回完成: hits=%s", len(dense_res["hits"]["hits"]))
    # Sparse 路：BM25 召回关键词重合候选。
    bm25_res = client.search(
        index=search_index,
        size=retr["bm25_topk"],
        query={"multi_match": {"query": f"{query} {q_terms}", "fields": ["title^2", "content"]}},
        _source=["chunk_uid", "doc_id", "chunk_id", "content", "entities", "actions", "constraints", "versions", "error_codes"],
    )
    logger.info("BM25 召回完成: hits=%s", len(bm25_res["hits"]["hits"]))

    by_id: Dict[str, Candidate] = {}
    dense_scores: Dict[str, float] = {}
    bm25_scores: Dict[str, float] = {}
    rule_scores: Dict[str, float] = {}

    def upsert(hit):
        # 合并不同召回通道的候选，防止同一 chunk 重复计算。
        s = hit["_source"]
        uid = s["chunk_uid"]
        if uid not in by_id:
            by_id[uid] = Candidate(chunk_uid=uid, doc_id=s["doc_id"], chunk_id=s["chunk_id"], content=s["content"])
        return uid, s

    for h in dense_res["hits"]["hits"]:
        uid, _ = upsert(h)
        dense_scores[uid] = float(h["_score"])

    for h in bm25_res["hits"]["hits"]:
        uid, src = upsert(h)
        bm25_scores[uid] = float(h["_score"])
        # Rule 路：按实体/版本/错误码/动作/约束命中计算规则得分。
        score = 0.0
        score += min(6.0, 2.0 * len(set(src.get("entities", [])) & set(q_tags.entities)))
        score += min(5.0, 2.5 * len(set(src.get("versions", [])) & set(q_tags.versions)))
        score += min(5.0, 2.5 * len(set(src.get("error_codes", [])) & set(q_tags.error_codes)))
        score += min(3.0, 1.0 * len(set(src.get("actions", [])) & set(q_tags.actions)))
        score += min(3.0, 1.2 * len(set(src.get("constraints", [])) & set(q_tags.constraints)))
        # 命名规范等专项术语命中，给额外加权，减少“相邻章节误召回”。
        doc_focus = extract_focus_terms(src.get("content", ""))
        score += min(6.0, 2.0 * len(set(doc_focus) & set(q_focus)))
        rule_scores[uid] = score

    dense_n = _norm(dense_scores)
    bm25_n = _norm(bm25_scores)
    rule_n = _norm(rule_scores)
    logger.info("分数归一化完成: dense=%s bm25=%s rule=%s", len(dense_n), len(bm25_n), len(rule_n))

    results: List[Candidate] = []
    doc_count = defaultdict(int)
    for uid, c in by_id.items():
        # 三路加权融合，得到最终排序分数。
        c.dense_norm = dense_n.get(uid, 0.0)
        c.bm25_norm = bm25_n.get(uid, 0.0)
        c.rule_score = rule_n.get(uid, 0.0)
        c.final_score = (
            weights["dense"] * c.dense_norm
            + weights["bm25"] * c.bm25_norm
            + weights["rule"] * c.rule_score
        )
        if c.final_score < thresholds["min_final_score"]:
            # 低于阈值直接过滤，减少“似是而非”结果。
            continue
        if doc_count[c.doc_id] >= thresholds["max_same_doc_results"]:
            # 限制同一文档入选数量，提升结果多样性。
            continue
        doc_count[c.doc_id] += 1
        results.append(c)

    # 返回 topN，作为最终给上层 RAG 的候选证据。
    results.sort(key=lambda x: x.final_score, reverse=True)
    final = results[: retr["final_topk"]]
    logger.info("检索完成: candidate=%s final=%s", len(results), len(final))
    return final


def diagnose_retrieve(
    query: str,
    model_name: str,
    index_name: str | None = None,
    top_detail: int = 20,
) -> Dict[str, Any]:
    """
    与 retrieve 使用相同召回与打分逻辑，额外输出原始分数、归一化分数、
    dense/bm25 排名、是否进入最终结果及过滤原因，便于调参。
    """
    app = load_yaml("config/app.yaml")
    retr = app["retrieval"]
    weights = app["weights"]
    thresholds = app["thresholds"]

    client = get_es_client()
    default_index = get_index_name()
    if index_name:
        search_index = index_name
    else:
        search_index = ",".join(get_registered_indices(default_index))

    q_tags = extract_tags(query)
    expanded_query = _expand_query(query)
    q_terms = _query_terms(expanded_query)
    q_focus = extract_focus_terms(expanded_query)
    q_dense = f"{expanded_query} {' '.join(q_tags.entities)}"
    q_vec = encode_texts([q_dense], model_name=model_name, batch_size=1)[0]

    dense_res = client.search(
        index=search_index,
        size=retr["dense_topk"],
        knn={
            "field": "dense_vector",
            "query_vector": q_vec,
            "k": retr["dense_topk"],
            "num_candidates": max(100, retr["dense_topk"] * 2),
        },
        _source=["chunk_uid", "doc_id", "chunk_id", "content", "entities", "actions", "constraints", "versions", "error_codes"],
    )
    bm25_res = client.search(
        index=search_index,
        size=retr["bm25_topk"],
        query={"multi_match": {"query": f"{query} {q_terms}", "fields": ["title^2", "content"]}},
        _source=["chunk_uid", "doc_id", "chunk_id", "content", "entities", "actions", "constraints", "versions", "error_codes"],
    )

    by_id: Dict[str, Dict] = {}
    dense_scores: Dict[str, float] = {}
    bm25_scores: Dict[str, float] = {}
    rule_scores: Dict[str, float] = {}
    dense_rank: Dict[str, int] = {}
    bm25_rank: Dict[str, int] = {}

    for rank, h in enumerate(dense_res["hits"]["hits"], start=1):
        s = h["_source"]
        uid = s["chunk_uid"]
        by_id[uid] = s
        dense_scores[uid] = float(h["_score"])
        dense_rank[uid] = rank

    for rank, h in enumerate(bm25_res["hits"]["hits"], start=1):
        s = h["_source"]
        uid = s["chunk_uid"]
        by_id[uid] = s
        bm25_scores[uid] = float(h["_score"])
        bm25_rank[uid] = rank
        score = 0.0
        score += min(6.0, 2.0 * len(set(s.get("entities", [])) & set(q_tags.entities)))
        score += min(5.0, 2.5 * len(set(s.get("versions", [])) & set(q_tags.versions)))
        score += min(5.0, 2.5 * len(set(s.get("error_codes", [])) & set(q_tags.error_codes)))
        score += min(3.0, 1.0 * len(set(s.get("actions", [])) & set(q_tags.actions)))
        score += min(3.0, 1.2 * len(set(s.get("constraints", [])) & set(q_tags.constraints)))
        doc_focus = extract_focus_terms(s.get("content", ""))
        score += min(6.0, 2.0 * len(set(doc_focus) & set(q_focus)))
        rule_scores[uid] = score

    dense_n = _norm(dense_scores)
    bm25_n = _norm(bm25_scores)
    rule_n = _norm(rule_scores)

    rows: List[DiagnoseRow] = []
    for uid, src in by_id.items():
        dr = dense_scores.get(uid, 0.0)
        br = bm25_scores.get(uid, 0.0)
        rr = rule_scores.get(uid, 0.0)
        fn = dense_n.get(uid, 0.0)
        bn = bm25_n.get(uid, 0.0)
        rn = rule_n.get(uid, 0.0)
        final = weights["dense"] * fn + weights["bm25"] * bn + weights["rule"] * rn
        doc_focus = extract_focus_terms(src.get("content", ""))
        matched = sorted(set(doc_focus) & set(q_focus))
        content = src.get("content", "")
        preview = content[:200] + ("..." if len(content) > 200 else "")
        rows.append(
            DiagnoseRow(
                chunk_uid=uid,
                doc_id=src.get("doc_id", ""),
                chunk_id=src.get("chunk_id", ""),
                content_preview=preview,
                dense_raw=dr,
                bm25_raw=br,
                rule_raw=rr,
                dense_norm=fn,
                bm25_norm=bn,
                rule_norm=rn,
                final_score=final,
                dense_rank=dense_rank.get(uid, 0),
                bm25_rank=bm25_rank.get(uid, 0),
                matched_focus=matched,
            )
        )

    # 与 retrieve 一致：按 by_id 插入顺序做阈值与单文档上限过滤，再按分数排序取 final_topk。
    for r in rows:
        r.in_final = False
        r.filter_reason = ""

    passed: List[DiagnoseRow] = []
    doc_count: Dict[str, int] = defaultdict(int)
    for r in rows:
        if r.final_score < thresholds["min_final_score"]:
            r.filter_reason = "below_min_final_score"
            continue
        if doc_count[r.doc_id] >= thresholds["max_same_doc_results"]:
            r.filter_reason = "max_same_doc_results"
            continue
        doc_count[r.doc_id] += 1
        passed.append(r)

    passed.sort(key=lambda x: x.final_score, reverse=True)
    final_rows = passed[: retr["final_topk"]]
    final_uids = [r.chunk_uid for r in final_rows]
    final_uid_set = set(final_uids)
    passed_uid_set = {r.chunk_uid for r in passed}
    for r in rows:
        if r.chunk_uid in final_uid_set:
            r.in_final = True
        elif not r.filter_reason and r.chunk_uid in passed_uid_set:
            r.filter_reason = "not_in_final_topk_after_sort"

    detail = sorted(rows, key=lambda x: x.final_score, reverse=True)[:top_detail]

    return {
        "query": query,
        "expanded_query": expanded_query,
        "q_terms_sample": q_terms[:200],
        "q_focus": q_focus,
        "search_index": search_index,
        "weights": weights,
        "thresholds": thresholds,
        "top_detail": [r.__dict__ for r in detail],
        "final_chunk_uids": final_uids,
    }
