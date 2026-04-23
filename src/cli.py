from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict, List

from elastic_transport import ConnectionError as EsConnectionError
from elasticsearch.helpers import bulk
from pypdf import PdfReader

from src.common.config import load_yaml
from src.common.es_client import build_es_diagnosis_hint, get_es_client, get_index_name
from src.common.env_utils import load_local_env_file
from src.common.index_registry import get_registered_indices, register_index
from src.common.logging_utils import setup_logging
from src.ingest.chunker import split_text
from src.ingest.tagger import build_enriched_text, extract_tags

logger = logging.getLogger(__name__)


def _preprocess_pdf_text(text: str) -> str:
    """
    对 PDF 抽取文本做轻量结构增强：
    - 保留原文
    - 提取“命名规范/表格”相关行，追加为结构化摘要，提升检索可命中性
    """
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    key_lines: List[str] = []
    for ln in lines:
        if ("类名" in ln or "常量" in ln or "命名规范" in ln) and (
            "驼峰" in ln or "大写" in ln or "下划线" in ln or "示例" in ln or "反例" in ln
        ):
            key_lines.append(ln)
    key_lines = key_lines[:30]
    if not key_lines:
        return text
    summary = "\n".join(f"[STRUCTURED_RULE] {x}" for x in key_lines)
    enhanced = f"{text}\n\n[STRUCTURED_SUMMARY]\n{summary}"
    logger.info("PDF 结构增强完成: summary_lines=%s", len(key_lines))
    return enhanced


def _read_documents(input_dir: Path) -> List[Dict]:
    # 支持目录递归导入，也支持单文件直接导入。
    docs = []
    if input_dir.is_file():
        candidates = [input_dir]
    else:
        candidates = sorted(input_dir.rglob("*"))
    for p in candidates:
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix not in {".txt", ".md", ".pdf"}:
            continue
        if suffix == ".pdf":
            # PDF 逐页抽取文本，拼接后进入统一切块/标签/向量流程。
            reader = PdfReader(str(p))
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
            text = _preprocess_pdf_text("\n".join(pages))
            logger.info("PDF 解析完成: file=%s pages=%s text_len=%s", p, len(reader.pages), len(text))
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
        docs.append({"doc_id": p.stem, "title": p.stem, "source": str(p), "text": text})
    logger.info("文档扫描完成: input_dir=%s doc_count=%s", input_dir, len(docs))
    return docs


def run_ingest(input_dir: str, rebuild: bool, index_name: str | None = None) -> None:
    from src.ingest.embedder import encode_texts

    # 入库阶段读取统一参数和 ES 连接。
    app = load_yaml("config/app.yaml")
    es = get_es_client()
    default_index = get_index_name()
    index = index_name or default_index
    model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
    logger.info("开始入库: input=%s rebuild=%s model=%s", input_dir, rebuild, model_name)
    try:
        info = es.info()
        logger.info("ES 连通成功: cluster=%s version=%s", info.get("cluster_name"), info.get("version", {}).get("number"))
    except Exception as exc:
        logger.exception("ES 连通失败，请检查 ES_URL/认证配置: %s", exc)
        logger.error("排查建议: %s", build_es_diagnosis_hint(exc))
        raise

    # rebuild=True 时重建索引，便于做参数 A/B 时清空历史数据。
    if rebuild and es.indices.exists(index=index):
        logger.info("删除旧索引: %s", index)
        es.indices.delete(index=index)
    docs = _read_documents(Path(input_dir))
    records: List[Dict] = []
    for d in docs:
        # 先切块，再做标签提取和增强文本构建。
        chunks = split_text(d["text"], app["chunk"]["size_chars"], app["chunk"]["overlap_chars"])
        for c in chunks:
            tags = extract_tags(c.content)
            enriched = build_enriched_text(c.content, tags)
            records.append(
                {
                    "chunk_uid": f'{d["doc_id"]}_{c.chunk_id}',
                    "doc_id": d["doc_id"],
                    "chunk_id": c.chunk_id,
                    "title": d["title"],
                    "content": c.content,
                    "content_enriched": enriched,
                    "entities": tags.entities,
                    "actions": tags.actions,
                    "constraints": tags.constraints,
                    "versions": tags.versions,
                    "error_codes": tags.error_codes,
                    "source": d["source"],
                }
            )
    logger.info("切块和标签阶段完成: record_count=%s", len(records))

    vectors = encode_texts(
        [r["content_enriched"] for r in records],
        model_name=model_name,
        batch_size=app["runtime"]["batch_size"],
    )
    if not vectors:
        print("no chunks found, nothing to ingest")
        logger.warning("无有效 chunk，终止入库")
        return
    # 向量维度从实际模型输出推断，避免手写维度不匹配。
    vec_dims = len(vectors[0])
    if not es.indices.exists(index=index):
        # 首次创建索引：同时包含文本字段、标签字段和向量字段。
        es.indices.create(
            index=index,
            mappings={
                "properties": {
                    "chunk_uid": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "title": {"type": "text"},
                    "content": {"type": "text"},
                    "content_enriched": {"type": "text"},
                    "entities": {"type": "keyword"},
                    "actions": {"type": "keyword"},
                    "constraints": {"type": "keyword"},
                    "versions": {"type": "keyword"},
                    "error_codes": {"type": "keyword"},
                    "source": {"type": "keyword"},
                    "dense_vector": {"type": "dense_vector", "dims": vec_dims, "index": True, "similarity": "cosine"},
                }
            },
        )
        logger.info("索引创建完成: index=%s dims=%s", index, vec_dims)
    register_index(index)
    for r, v in zip(records, vectors):
        r["dense_vector"] = v

    # 批量写入 ES，减少逐条写入的网络和序列化开销。
    actions = ({"_index": index, "_id": r["chunk_uid"], "_source": r} for r in records)
    bulk(es, actions)
    logger.info("批量写入完成: index=%s count=%s", index, len(records))
    print(f"ingested {len(records)} chunks into {index}")


def run_query(text: str, index_name: str | None = None) -> None:
    from src.retrieval.pipeline import retrieve

    # 查询阶段重用同一 embedding 模型，保证向量空间一致。
    model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
    default_index = get_index_name()
    if index_name:
        search_index = index_name
    else:
        search_index = ",".join(get_registered_indices(default_index))
    logger.info("开始查询: text=%s model=%s index=%s", text, model_name, search_index)
    try:
        result = retrieve(text, model_name=model_name, index_name=index_name)
    except EsConnectionError as exc:
        logger.exception("查询失败: 无法连接 ES，请检查 ES_URL/认证配置: %s", exc)
        logger.error("排查建议: %s", build_es_diagnosis_hint(exc))
        raise
    logger.info("查询完成: result_count=%s", len(result))
    print(json.dumps([r.__dict__ for r in result], ensure_ascii=False, indent=2))


def run_build_dict(
    input_dir: str,
    output: str,
    top_n: int,
    tags_per_doc: int,
    min_chars: int,
    max_chars: int,
    exclude_existing: bool,
) -> None:
    from src.dict_mining.corpus_vocab import mine_domain_terms

    out = Path(output)
    n = mine_domain_terms(
        Path(input_dir),
        out,
        top_n=top_n,
        tags_per_doc=tags_per_doc,
        min_chars=min_chars,
        max_chars=max_chars,
        exclude_existing=exclude_existing,
    )
    print(f"wrote {len(n)} candidate terms to {out.resolve()}")
    print(
        "next: human review the file, then merge lines into "
        "config/dictionaries/entities.txt | actions.txt | constraints.txt | focus_terms.txt as needed, "
        "then run: python -m src.cli ingest ... --rebuild"
    )


def run_diagnose(text: str, index_name: str | None = None, top_detail: int = 20) -> None:
    from src.retrieval.pipeline import diagnose_retrieve

    model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
    default_index = get_index_name()
    if index_name:
        search_index = index_name
    else:
        search_index = ",".join(get_registered_indices(default_index))
    logger.info("开始诊断检索: text=%s model=%s index=%s top_detail=%s", text, model_name, search_index, top_detail)
    try:
        payload = diagnose_retrieve(text, model_name=model_name, index_name=index_name, top_detail=top_detail)
    except EsConnectionError as exc:
        logger.exception("诊断失败: 无法连接 ES: %s", exc)
        logger.error("排查建议: %s", build_es_diagnosis_hint(exc))
        raise
    logger.info("诊断完成: final_count=%s", len(payload.get("final_chunk_uids", [])))
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    # 统一 CLI 入口：便于脚本化调试 ingest/query 两条主链路。
    # 先尝试自动加载项目根目录 .env，避免每次手动 source。
    load_local_env_file()
    setup_logging()
    logger.info("CLI 启动")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("ingest")
    i.add_argument("--input", required=True)
    i.add_argument("--rebuild", action="store_true")
    i.add_argument("--index", required=False, help="可选：指定导入索引名")

    q = sub.add_parser("query")
    q.add_argument("--text", required=True)
    q.add_argument("--index", required=False, help="可选：指定查询索引名；不填则跨所有已注册索引查询")

    d = sub.add_parser("diagnose", help="输出检索各环节分数与过滤原因，便于调参")
    d.add_argument("--text", required=True, help="查询文本")
    d.add_argument("--index", required=False, help="可选：指定查询索引名；不填则跨所有已注册索引查询")
    d.add_argument(
        "--top-detail",
        type=int,
        default=20,
        help="按最终分数排序后，输出前 N 条候选的明细（默认 20）",
    )

    bd = sub.add_parser(
        "build-dict",
        help="从专业语料(txt/md/pdf)挖掘候选领域词，写入文件供人工整理后并入 config/dictionaries/",
    )
    bd.add_argument("--input", required=True, help="语料文件或目录（递归），与 ingest 支持的类型一致")
    bd.add_argument(
        "--output",
        required=True,
        help="输出候选词文件路径（每行一词），建议写到 config/dictionaries/ 下新文件名",
    )
    bd.add_argument("--top-n", type=int, default=300, help="输出前 N 个候选词（默认 300）")
    bd.add_argument(
        "--tags-per-doc",
        type=int,
        default=120,
        help="每个文档用 jieba TF-IDF 抽取的上限条数，越大越全但更慢（默认 120）",
    )
    bd.add_argument("--min-chars", type=int, default=2, help="词最小字符长度（默认 2）")
    bd.add_argument("--max-chars", type=int, default=32, help="词最大字符长度（默认 32）")
    bd.add_argument(
        "--no-exclude-existing",
        action="store_true",
        help="不去重已有 config/dictionaries/*.txt 中的词（默认会排除已出现词条）",
    )

    args = parser.parse_args()
    if args.cmd == "ingest":
        run_ingest(args.input, args.rebuild, args.index)
    elif args.cmd == "query":
        run_query(args.text, args.index)
    elif args.cmd == "diagnose":
        run_diagnose(args.text, args.index, args.top_detail)
    elif args.cmd == "build-dict":
        run_build_dict(
            args.input,
            args.output,
            args.top_n,
            args.tags_per_doc,
            args.min_chars,
            args.max_chars,
            exclude_existing=not args.no_exclude_existing,
        )


if __name__ == "__main__":
    main()
