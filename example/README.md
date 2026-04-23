# PDF 示例知识库构建与测试说明（阿里巴巴 Java 开发手册）

本文档演示如何将 `example/阿里巴巴Java开发手册.pdf` 导入指定 ES 索引，并完成检索与评测。

## 1. 示例参数

- 示例文件：`example/阿里巴巴Java开发手册.pdf`
- 示例索引：`kb_alibaba_java_manual`

---

## 2. 示例脚本与环境变量说明（完整）

`example` 目录下的脚本**均不提供** argparse 风格命令行参数（无 `--foo`），通过 **环境变量** 控制行为。主工程 CLI（`python -m src.cli ingest|query|diagnose|build-dict`）的**全部子命令与参数**见仓库根目录 [README.md](../README.md) 第 5.0 节（其中 **`build-dict`** 用于从语料挖掘词典候选，见 §5.0.4）。

### 2.1 `run_demo.sh`（一键演示：入库 + 查询 + `_count`）

在仓库根目录执行：`bash example/run_demo.sh`。脚本会 `cd` 到工程根、激活 `.venv`，然后依次执行入库与三条固定查询。

| 变量名 | 是否必须 | 默认 / 行为 | 说明 |
| --- | --- | --- | --- |
| `ES_PASSWORD` | **演示前必须可用** | 无 | 若当前 shell **未**设置 `ES_PASSWORD`，脚本会**交互式** `read -s` 提示输入。`curl` 与 `src.cli` 均依赖该密码。 |
| `ES_URL` | 可选 | `https://localhost:9200` | 仅当变量已存在时保留；否则设为默认值（`${VAR:-default}` 语义）。 |
| `ES_USERNAME` | 可选 | `elastic` | 同上。 |
| `ES_VERIFY_CERTS` | 可选 | `false` | 本地自签证书调试常用。 |
| `LOG_LEVEL` | 可选 | `INFO` | 传给应用日志级别。 |
| `DEMO_INDEX` | 可选 | `kb_alibaba_java_manual` | 传给 `ingest --index` 与三条 `query --index`。 |
| `DEMO_FILE` | 可选 | `example/阿里巴巴Java开发手册.pdf` | 传给 `ingest --input`。可为**单文件**或**目录**（与主 CLI 一致）。 |

脚本**固定**使用 `ingest ... --rebuild`：每次运行会**删除并重建** `DEMO_INDEX` 对应索引后再导入，适合演示；若要在该索引上做**增量追加**，请直接使用根目录 README 中的 `ingest` 命令且**不要**加 `--rebuild`。

### 2.2 `eval_demo.py`（小样本自动评测）

执行：`python example/eval_demo.py`（建议在工程根目录、已 `source .venv`）。

| 变量名 | 是否必须 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `EVAL_INDEX` | 可选 | `kb_alibaba_java_manual` | 传给 `retrieve(..., index_name=...)`，即只在该索引上评测。 |
| `EVAL_SEMANTIC_THRESHOLD` | 可选 | `0.55` | 语义通道判定用的**余弦相似度**阈值（脚本内对 query 与 TopK 向量做点积，模型为归一化向量时等价于余弦相似度）。调高更严、调低更宽。 |
| `EMBED_MODEL` | 可选 | `shibing624/text2vec-base-chinese` | 与主工程一致；语义通道与 `retrieve` 共用该模型编码。 |

脚本内置 3 条固定 `EvalCase`，无命令行参数可改案例列表。输出包含：关键词 Top1/Top2、语义 Top1/Top2、融合（关键词或语义任一命中）及汇总命中率。

### 2.3 `test_case_demo.py`（单条回归用例）

执行：`python example/test_case_demo.py`。退出码：`0` 为通过，`1` 为失败（便于 CI）。

| 变量名 | 是否必须 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `EVAL_INDEX` | 可选 | `kb_alibaba_java_manual` | 评测目标索引，传给 `retrieve`。 |
| `EMBED_MODEL` | 可选 | `shibing624/text2vec-base-chinese` | 与 `retrieve` 一致。 |

固定查询：`equals 比较时应避免什么写法`；在前 1～2 条结果正文中检查是否出现任一期望关键词（含 `equals`、`NullPointerException`、`Objects.equals`、`常量`）。

### 2.4 调参排查（可选，主 CLI）

与 `query` 相同索引与逻辑，查看各路分数与过滤原因：

```bash
python -m src.cli diagnose --text "equals 比较时应避免什么写法" --index "kb_alibaba_java_manual"
```

参数说明见根目录 [README.md](../README.md) §5.0.3。

---

## 3. 导入步骤

```bash
cd /Users/pengjian/work/workspace-py/uai-es-rag-retrieval
source .venv/bin/activate

export ES_URL="https://localhost:9200"
export ES_USERNAME="elastic"
export ES_PASSWORD="你的密码"
export ES_VERIFY_CERTS="false"

python -m src.cli ingest --input "example/阿里巴巴Java开发手册.pdf" --rebuild --index "kb_alibaba_java_manual"
```

## 4. 查询步骤

```bash
# 指定索引查询
python -m src.cli query --text "equals 比较时应避免什么写法" --index "kb_alibaba_java_manual"

# 不指定索引：跨所有已注册索引查询（逗号拼接）
python -m src.cli query --text "线程池创建有哪些推荐方式"
```

## 5. 一键演示

```bash
bash example/run_demo.sh
```

环境变量覆盖方式示例（与 §2.1 对照）：

```bash
export DEMO_INDEX="my_manual_index"
export DEMO_FILE="example/阿里巴巴Java开发手册.pdf"
bash example/run_demo.sh
```

## 6. 自动评测与测试

```bash
# 自动评测（双通道：关键词+语义）
export EVAL_INDEX="kb_alibaba_java_manual"
python example/eval_demo.py

# 可调语义阈值（见 §2.2）
export EVAL_SEMANTIC_THRESHOLD=0.60
python example/eval_demo.py

# 单条测试用例
python example/test_case_demo.py
```

## 7. 注意事项

- 若你导入了多个知识库，请务必给每个知识库分配不同索引名。
- 未指定 `--index` 查询时，程序会跨所有已注册索引联合检索。
- 索引注册表存放在 `config/index_registry.json`，重启后不会丢失。
- 当你修改了词典或规则（例如 `focus_terms.txt`）后，需要重新执行 `--rebuild` 导入，检索效果才会更新。
