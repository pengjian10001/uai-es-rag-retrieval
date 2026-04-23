from __future__ import annotations

import os
import unittest

from src.retrieval.pipeline import retrieve


class TestKnowledgeBaseIntegration(unittest.TestCase):
    """集成测试：验证本地知识库导入后可检索。"""

    @unittest.skipUnless(
        os.getenv("RUN_ES_INTEGRATION_TEST", "0") == "1",
        "未开启 RUN_ES_INTEGRATION_TEST=1，跳过 ES 集成测试。",
    )
    def test_retrieve_after_ingest(self) -> None:
        model_name = os.getenv("EMBED_MODEL", "shibing624/text2vec-base-chinese")
        index_name = os.getenv("EVAL_INDEX", "kb_alibaba_java_manual")
        query = "equals 比较时应避免什么写法"
        result = retrieve(query, model_name=model_name, index_name=index_name)
        self.assertTrue(len(result) > 0, "检索结果为空，说明知识库不可用")

        top_contents = [x.content for x in result[:2]]
        merged = "\n".join(top_contents)
        expected = ["equals", "NullPointerException", "Objects.equals", "常量"]
        self.assertTrue(any(k in merged for k in expected), "Top2 未命中预期语义关键词")


if __name__ == "__main__":
    unittest.main()
