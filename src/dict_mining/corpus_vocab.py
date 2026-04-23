from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Set

import jieba.analyse
from pypdf import PdfReader

from src.common.config import ROOT

logger = logging.getLogger(__name__)

# 常见虚词/泛词，降低对专业词表的污染（可按领域再裁剪）。
_STOPWORDS: Set[str] = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "与",
    "或",
    "等",
    "及",
    "为",
    "有",
    "对",
    "中",
    "可",
    "将",
    "不",
    "要",
    "应",
    "需",
    "如",
    "若",
    "则",
    "即",
    "以",
    "从",
    "到",
    "由",
    "被",
    "其",
    "该",
    "此",
    "一个",
    "可以",
    "进行",
    "使用",
    "通过",
    "根据",
    "如下",
    "以下",
    "以上",
    "不能",
    "必须",
    "禁止",
    "推荐",
    "说明",
    "示例",
    "注意",
    "规定",
    "要求",
}

_ALPHA_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9_.]{2,48}\b")


def _read_plain_documents(input_path: Path) -> List[str]:
    """
    读取 txt/md/pdf 纯文本（字典挖掘不做 ingest 里的 PDF 结构增强，保持领域无关）。
    """
    texts: List[str] = []
    if input_path.is_file():
        candidates = [input_path]
    else:
        candidates = sorted(input_path.rglob("*"))
    for p in candidates:
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf not in {".txt", ".md", ".pdf"}:
            continue
        if suf == ".pdf":
            reader = PdfReader(str(p))
            parts = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(parts)
            logger.info("PDF 读取: file=%s pages=%s chars=%s", p.name, len(reader.pages), len(text))
        else:
            text = p.read_text(encoding="utf-8", errors="ignore")
            logger.info("文本读取: file=%s chars=%s", p.name, len(text))
        if text.strip():
            texts.append(text)
    logger.info("语料读取完成: file_count=%s", len(texts))
    return texts


def _load_existing_dictionary_terms(dictionaries_dir: Path) -> Set[str]:
    """加载已有词典行，用于 --exclude-existing 去重。"""
    known: Set[str] = set()
    if not dictionaries_dir.is_dir():
        return known
    for path in dictionaries_dir.glob("*.txt"):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            w = line.strip()
            if w:
                known.add(w)
    logger.info("已加载现有词典词条数: %s", len(known))
    return known


def _acceptable_term(w: str, min_chars: int, max_chars: int) -> bool:
    w = w.strip()
    if not w or w in _STOPWORDS:
        return False
    if len(w) < min_chars or len(w) > max_chars:
        return False
    if w.isdigit():
        return False
    # 过滤纯标点
    if all(not c.isalnum() and not ("\u4e00" <= c <= "\u9fff") for c in w):
        return False
    return True


def mine_domain_terms(
    input_path: Path,
    output_path: Path,
    top_n: int = 300,
    tags_per_doc: int = 120,
    min_chars: int = 2,
    max_chars: int = 32,
    exclude_existing: bool = True,
    alpha_weight: float = 0.15,
) -> List[str]:
    """
    跨文档聚合 jieba TF-IDF 关键词 + 英文类标识符，输出候选词列表（按分数降序）。
    """
    texts = _read_plain_documents(input_path)
    if not texts:
        logger.warning("未读取到任何文本，退出")
        return []

    existing: Set[str] = set()
    if exclude_existing:
        dict_dir = ROOT / "config" / "dictionaries"
        if dict_dir.is_dir():
            existing = _load_existing_dictionary_terms(dict_dir)

    scores: DefaultDict[str, float] = defaultdict(float)

    for i, blob in enumerate(texts):
        for w, wt in jieba.analyse.extract_tags(blob, topK=tags_per_doc, withWeight=True):
            w = str(w).strip()
            if not _acceptable_term(w, min_chars, max_chars):
                continue
            if w in existing:
                continue
            scores[w] += float(wt)
        for m in _ALPHA_TOKEN.findall(blob):
            if not _acceptable_term(m, 3, max_chars):
                continue
            if m in existing:
                continue
            scores[m] += alpha_weight
        if (i + 1) % 10 == 0:
            logger.info("已处理文档数: %s/%s", i + 1, len(texts))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    picked = [w for w, _ in ranked[:top_n]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(picked) + ("\n" if picked else ""), encoding="utf-8")
    logger.info("已写入候选词: path=%s count=%s", output_path, len(picked))
    return picked
