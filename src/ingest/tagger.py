from __future__ import annotations

import re
from dataclasses import dataclass
import logging
from typing import List, Set

from src.common.config import ROOT

logger = logging.getLogger(__name__)


VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)?\b", flags=re.IGNORECASE)
ERROR_RE = re.compile(r"\b(?:ERR|E|CODE)[-_]?\d{3,6}\b", flags=re.IGNORECASE)


@dataclass
class Tags:
    entities: List[str]
    actions: List[str]
    constraints: List[str]
    versions: List[str]
    error_codes: List[str]


def _load_dict(filename: str) -> List[str]:
    # 词典是规则抽取的核心输入，缺失时返回空列表，保证流程不中断。
    path = ROOT / "config" / "dictionaries" / filename
    if not path.exists():
        logger.warning("词典不存在: %s", path)
        return []
    terms = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    logger.info("词典加载完成: %s terms=%s", filename, len(terms))
    return terms


ENTITIES = _load_dict("entities.txt")
ACTIONS = _load_dict("actions.txt")
CONSTRAINTS = _load_dict("constraints.txt")
FOCUS_TERMS = _load_dict("focus_terms.txt")


def _hits(text: str, terms: List[str]) -> List[str]:
    # 使用去重集合避免重复命中影响后续 rule 打分。
    found: Set[str] = set()
    for t in terms:
        if t in text:
            found.add(t)
    return sorted(found)


def extract_tags(text: str) -> Tags:
    # 混合“词典匹配 + 正则匹配”提取结构化标签。
    tags = Tags(
        entities=_hits(text, ENTITIES),
        actions=_hits(text, ACTIONS),
        constraints=_hits(text, CONSTRAINTS),
        versions=sorted(set(VERSION_RE.findall(text))),
        error_codes=sorted(set(ERROR_RE.findall(text))),
    )
    logger.info(
        "标签提取完成: entities=%s actions=%s constraints=%s versions=%s error_codes=%s",
        len(tags.entities),
        len(tags.actions),
        len(tags.constraints),
        len(tags.versions),
        len(tags.error_codes),
    )
    return tags


def extract_focus_terms(text: str) -> List[str]:
    # 专项关键词用于“规范/表格类”文本增强和检索精排。
    return _hits(text, FOCUS_TERMS)


def build_enriched_text(content: str, tags: Tags) -> str:
    # 把结构化标签拼到原文前，放大小模型对业务关键信号的区分能力。
    focus_terms = extract_focus_terms(content)
    parts = [
        f"[ENTITIES] {' '.join(tags.entities)}",
        f"[ACTIONS] {' '.join(tags.actions)}",
        f"[CONSTRAINTS] {' '.join(tags.constraints)}",
        f"[VERSIONS] {' '.join(tags.versions)}",
        f"[ERRORS] {' '.join(tags.error_codes)}",
        f"[FOCUS] {' '.join(focus_terms)}",
        f"[CONTENT] {content}",
    ]
    enriched = "\n".join(parts)
    logger.info("增强文本构建完成: content_len=%s enriched_len=%s", len(content), len(enriched))
    return enriched
