# uai-es-rag-retrieval

**本地知识库混合检索**：Elasticsearch 8 + 中文句向量（Sentence-Transformers），dense + BM25 + rule 融合；可作 RAG 的**检索子系统**（无内置 LLM 生成）。

## 1. 这个工程要解决什么问题

本工程用于在**纯本地、低算力环境**（如 Intel Mac 16G）下，构建可用的中文知识库检索系统，目标是：

- 不依赖云端大模型
- 把本地文档（txt/md/pdf）导入知识库
- 通过语义检索找到与问题最相关的内容
- 通过混合检索提升稳定性（dense + bm25 + rule）

### 1.1 仓库目录结构

下面是本仓库的**主要**目录与文件（不含虚拟环境 `.venv`、本地密钥 `.env`、以及运行产生的 `logs/` 下日志内容）。更细的 ES / Embedding / 依赖说明见 **§2.3～§2.5**。

```
uai-es-rag-retrieval/
├── README.md                 # 本说明（部署、CLI、技术栈）
├── requirements.txt          # Python 依赖版本锁定
├── .env.example              # 环境变量模板（复制为 .env 使用）
├── .gitignore
│
├── config/                   # 运行时配置（非密钥）
│   ├── app.yaml              # 切块、检索 topK、融合权重与阈值等
│   ├── es.yaml               # ES 默认 URL、默认索引名等（可被环境变量覆盖）
│   ├── index_registry.json   # 程序写入的「已使用索引名」列表（跨重启保留）
│   └── dictionaries/         # 规则标签与 focus 词词典（纯文本，一行一词）
│       ├── entities.txt
│       ├── actions.txt
│       ├── constraints.txt
│       └── focus_terms.txt
│
├── src/                      # 主代码（以 `python -m src.cli` 为入口）
│   ├── cli.py                # 命令行：ingest / query / diagnose / build-dict；PDF 与 ES 建索引、bulk
│   ├── common/               # 跨模块公共能力
│   │   ├── config.py         # 工程根路径、YAML 加载
│   │   ├── env_utils.py      # 自动加载项目根 `.env`
│   │   ├── es_client.py      # Elasticsearch 客户端与索引名解析、连接排查提示
│   │   ├── index_registry.py # 读写 `config/index_registry.json`
│   │   └── logging_utils.py  # 控制台 + 文件日志初始化
│   ├── ingest/               # 入库侧：切块、标签、向量、（可选）bulk 封装
│   │   ├── chunker.py        # 按字符窗口与重叠切分正文为 chunk
│   │   ├── tagger.py         # 词典 + 正则抽取标签；构建 enriched 文本
│   │   ├── embedder.py       # SentenceTransformer 句向量编码
│   │   └── indexer_es.py     # bulk 写入 ES 的封装（主流程以 cli 内联逻辑为准）
│   ├── retrieval/            # 检索侧
│   │   └── pipeline.py       # dense + BM25 + rule 融合；diagnose 诊断输出
│   ├── dict_mining/          # 领域词挖掘（入库前可选）
│   │   └── corpus_vocab.py   # 从语料抽取候选词（jieba TF-IDF + 英文标识符）
│   └── eval/                 # 评测扩展占位
│       └── runner.py         # A/B 评测脚手架（当前仅占位打印）
│
├── example/                  # 示例数据与脚本
│   ├── README.md             # 阿里 PDF 示例：环境变量、一键脚本说明
│   ├── *.pdf                 # 示例 PDF 文件名以 example/README 为准
│   ├── run_demo.sh           # 一键：入库（rebuild）+ 示例 query + `_count`
│   ├── eval_demo.py          # 小样本关键词 + 语义双通道命中率评测
│   └── test_case_demo.py     # 单条 equals 规约回归测试（退出码供 CI）
│
├── tests/                    # 自动化测试
│   └── test_knowledge_base_integration.py  # 可选 ES 联调：需环境变量开启
│
├── scripts/                  # 运维辅助 shell（路径/参数按本机修改）
│   ├── start_es.sh           # 启动本地 ES（内含示例 ES_HOME 路径，需按本机改）
│   ├── init_index.sh         # 调用 CLI：`data/raw` + `--rebuild` 入库
│   ├── rebuild_kb.sh         # 与 init_index 相同：对 `data/raw` 全量重建导入
│   └── eval_ab.sh            # A/B 占位：提示在 `src/eval/runner.py` 扩展指标
│
└── data/raw/                 # 可选：放置待导入样例文档（如 sample.md）
```

**根目录文件补充说明**


| 文件                 | 作用                                                       |
| ------------------ | -------------------------------------------------------- |
| `README.md`        | 工程说明与操作手册。                                               |
| `requirements.txt` | `pip install` 依赖列表。                                      |
| `.env.example`     | 可复制为 `.env`，配置 `ES_*`、`EMBED_MODEL` 等；**不要**把真实密码提交到版本库。 |
| `.gitignore`       | 忽略 `.venv`、`logs`、`.env` 等本地文件。                          |


`**logs/`**：运行后由 `logging_utils` 创建，默认写入 `logs/app.log`，无需手建目录。

---

## 2. 实现原理（如何实现）

### 2.1 入库流程（离线）

- 文档读取：支持 `txt`、`md`、`pdf`
- 文本切块：按 `chunk_size` 和 `overlap` 切分
- 规则标签：抽取实体、动作词、约束词、版本号、错误码
- 增强文本：将标签拼接到正文前，增强小模型区分能力
- 向量编码：本地 embedding 模型转向量
- 写入 ES：保存原文、标签、向量
- 索引注册：自动记录用户创建的索引，重启后不丢失

**领域词典（可选预处理）**：面向**不同专业语料**时，建议先用语料挖掘候选词，经人工筛选后写入 `config/dictionaries/*.txt`，再执行 `ingest --rebuild`，使标签抽取与 rule 打分带上领域信号。工具与参数见 **§5.0.4**。

### 2.2 检索流程（在线）

- query 预处理：分词 + 标签抽取
- Dense 召回：向量 knn 语义检索
- BM25 召回：关键词匹配检索
- Rule 打分：标签命中加权
- 线性融合：输出最终 topK 结果
- 索引路由：支持指定索引查询，或跨全部已注册索引查询

### 2.3 Elasticsearch：使用位置、依赖特性与功能对照

本工程通过官方 `**elasticsearch` Python 客户端**（`requirements.txt` 中版本与 ES 8.x 服务端匹配）访问集群。涉及文件与职责如下。


| 代码位置                                                          | 使用的 ES 能力                                                                                                                                                                        | 完成的功能                                                                                                                                                                                        |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/common/es_client.py`                                     | 客户端构造（`Elasticsearch(...)`）：`ES_URL`、`basic_auth` / `api_key`、`verify_certs`、`ca_certs`、`request_timeout`                                                                        | 统一连接与认证，供入库与检索复用。                                                                                                                                                                            |
| `src/cli.py`（`ingest`）                                        | `**indices.exists` / `indices.delete` / `indices.create**`；`**bulk**`（`elasticsearch.helpers`）                                                                                   | 判断索引是否存在；`--rebuild` 时删除索引；首次写入前按推断的向量维度创建 **mapping**；批量写入文档；`_id` 使用 `chunk_uid` 实现覆盖式更新。                                                                                                  |
| `src/ingest/indexer_es.py`                                    | `**bulk**`                                                                                                                                                                       | 与主流程类似的 bulk 封装（便于扩展重试等；当前主入口仍以 `cli.py` 为准）。                                                                                                                                                |
| `src/retrieval/pipeline.py`（`retrieve` / `diagnose_retrieve`） | `**search` + `knn**`（`dense_vector` 字段、`query_vector`、`k`、`num_candidates`）；`**search` + `query.multi_match**`（`title^2`、`content`）；`**index` 参数为逗号分隔的多个索引名**；`**_source` 字段过滤** | **Dense 路**：近似 kNN 向量召回，依赖 mapping 中 `**dense_vector**` 与 **余弦相似度**（与入库时向量 **L2 归一化**一致）。**BM25 路**：全文检索与字段加权（`title` 权重更高）。**跨库检索**：未指定单索引时，对已注册索引用逗号拼接，一次请求多索引。返回正文字段供 **Rule 路**在应用层融合打分。 |


依赖的 **ES 侧特性小结**（缺一则当前实现需改写）：

1. `**dense_vector` 字段类型** + `**knn` 查询`**：语义召回。
2. `**text` 字段上的全文检索（底层 BM25）** + `**multi_match`**：关键词召回。
3. `**keyword` 类型**（含多值）：`chunk_uid`、标签数组等，用于过滤、展示与规则命中。
4. **Bulk API + 显式 `_id`**：批量导入与按 `chunk_uid` 幂等写入。
5. **多索引只读查询**（逗号分隔 index 表达式）：与 `config/index_registry.json` 配合的跨库检索。

索引名在应用层的登记与读取见 `src/common/index_registry.py`（**本地 JSON 文件**，不依赖 ES 插件）。

### 2.4 Embedding 模型：使用位置、默认模型与可替代性


| 代码位置                                                                   | 作用                                                                                                                                                                                                     |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/ingest/embedder.py`                                               | 使用 `**sentence_transformers.SentenceTransformer`** 加载模型；`encode(..., normalize_embeddings=True)` 输出 **L2 归一化**向量，与 ES `**dense_vector` + cosine kNN** 一致。模型实例按 `model_name` `**lru_cache` 缓存**，避免重复加载。 |
| `src/cli.py`                                                           | **入库**：对 `content_enriched` 批量编码写入 ES；**查询 / 诊断**：对增强后的查询文本编码，作为 kNN 的 `query_vector`。模型名来自环境变量 `**EMBED_MODEL`**，未设置时默认为 `**shibing624/text2vec-base-chinese**`。                                      |
| `src/retrieval/pipeline.py`                                            | `retrieve` / `diagnose_retrieve` 中调用 `encode_texts` 生成查询向量。                                                                                                                                            |
| `example/eval_demo.py`                                                 | 语义评测通道：对 query 与 TopK 正文再次编码，用 **向量点积**（归一化后等价余弦相似度）与阈值比较。                                                                                                                                             |
| `example/test_case_demo.py`、`tests/test_knowledge_base_integration.py` | 通过 `retrieve` **间接**使用同一套向量空间。                                                                                                                                                                         |


**默认模型**：`shibing624/text2vec-base-chinese`（中文句向量，体积与速度适合本地 CPU）。  

**是否可换其他模型**：可以。只要仍通过 `SentenceTransformer` 能加载（通常为 **Hugging Face Hub** 上的兼容模型），并设置 `**EMBED_MODEL` 环境变量** 即可。**注意**：更换模型一般会改变 **向量维度**；若目标索引已按旧维度建过 mapping，需对该索引 `**ingest --rebuild`**（或删索引后重建），否则会因维度不一致写入/查询失败。更换后建议重新评测检索效果（不同模型分布与召回差异较大）。

#### 替换本地 Embedding 模型的操作步骤

1. **选定模型 ID**
  使用可被 `sentence_transformers.SentenceTransformer` 直接加载的名称，一般为 **Hugging Face Hub** 上的模型 ID（例如 `BAAI/bge-small-zh-v1.5`）。需满足：能输出**固定维度**的句向量；本工程已对向量做 **L2 归一化**，与 ES **cosine** kNN 一致，无需改代码。
2. **配置环境变量**（二选一或同时配置，优先级以运行环境为准）
  - 编辑项目根目录 `**.env`**（推荐）：  
   `EMBED_MODEL=<你的模型ID>`  
  - 或在 shell 中临时导出：  
  `export EMBED_MODEL="<你的模型ID>"`  
   未设置时仍使用默认 `shibing624/text2vec-base-chinese`。
3. **首次拉取模型**
  第一次编码时会从 Hub **自动下载**权重到本机缓存（通常位于 `~/.cache/huggingface/`）。离线或网络受限时，需事先把模型缓存拷到该机器，或配置 `HF_HOME` / 镜像站等（属 Hugging Face 生态通用做法，此处不展开）。
4. **必须对已有索引全量重建（维度与向量空间已变）**
  对**每个**要写向量的索引执行一次带 `**--rebuild`** 的入库，让 ES 按**新向量维度**删除旧索引并重建 mapping，再写入新向量。示例：  
   `python -m src.cli ingest --input "你的数据目录或文件" --rebuild --index "你的索引名"`  
   若跳过重建，可能出现：**写入报错**（`dense_vector` 维度与 mapping 不符）或**检索结果异常**（旧向量与新 query 向量不在同一空间）。
5. **保证「入库」与「查询」使用同一 `EMBED_MODEL`**
  同一套环境里，`ingest`、`query`、`diagnose` 以及 `example/eval_demo.py` 等**必须共用**同一模型名；否则语义通道无效或结果不可解释。
6. **换模后建议自测**
  执行若干典型 `query` / `diagnose`，必要时重跑 `example/eval_demo.py` 并视情况调整 `config/app.yaml` 中的权重与 `min_final_score`（不同模型分数分布不同）。

**说明**：`src/ingest/embedder.py` 内对模型实例做了 `**lru_cache`**；正常每次在终端新开进程运行 CLI 无影响。若你在**同一长期运行的 Python 进程**里热切换 `EMBED_MODEL`，需自行重启进程或清空缓存，否则仍可能沿用旧模型。

### 2.5 Python 依赖一览（`requirements.txt`）

以下按文件中的声明列出；**主业务路径**指 `src/` 与 `example/` 下的常用流程。


| 依赖包                                                               | 在主业务路径中的用途                                                        | 说明                                                                            |
| ----------------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `**elasticsearch`**                                               | ES 连接、索引管理、bulk、`search`（kNN + `multi_match`）                     | 与 **§2.3** 对应；服务端建议 8.x。                                                      |
| `**sentence-transformers`**                                       | `embedder.py` 加载与推理句向量                                            | 与 **§2.4** 对应；会间接依赖 PyTorch 等（由 pip 解析安装）。                                    |
| `**jieba`**                                                       | `pipeline.py` 查询分词；`dict_mining/corpus_vocab.py` 中 `jieba.analyse.extract_tags` 做语料关键词挖掘 | 分词提升 BM25；TF-IDF 用于 `build-dict` 候选专业词。                                            |
| `**pypdf**`                                                       | `src/cli.py` 中读取 PDF 页文本                                          | 仅解析 PDF，不参与检索打分。                                                              |
| `**PyYAML**`                                                      | `src/common/config.py` 的 `load_yaml`                              | 读取 `config/app.yaml`、`config/es.yaml` 等。                                      |
| `**numpy**`                                                       | `example/eval_demo.py` 中语义命中判定（向量点积）                              | 评测脚本专用；核心检索链路不直接 `import numpy`。                                              |
| `**tqdm` / `rapidfuzz` / `scikit-learn` / `fastapi` / `uvicorn**` | 当前仓库 `**src/` 与 `example/` 中未见直接 `import**`                       | 已列入 `requirements.txt`，可能为预留、历史脚本或上游库的传递依赖；精简前请在本地完整跑通 **入库 + 检索 + 评测** 后再删改。 |


---

## 3. 部署需要什么依赖

### 3.1 系统依赖

- Python 3.9+
- 本地 Elasticsearch 8.x（已测试 8.15.3）
- 已安装并可运行的本地 Java 环境（或 ES 自带 JDK）

### 3.2 Python 依赖

**完整逐项说明见上文 §2.5**；安装命令：

```bash
pip install -r requirements.txt
```

---

## 4. 如何部署（一步步）

### 4.1 创建环境并安装依赖

```bash
cd /Users/pengjian/work/workspace-py/uai-es-rag-retrieval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.2 配置 ES 连接参数

```bash
cp .env.example .env
```

说明：

- `src.cli` 会自动读取项目根目录 `.env`（无需每次手动 `source .env`）
- 若你在 shell 中已 `export` 了同名变量，shell 变量优先级更高
- 工程默认回退配置（`config/es.yaml`）已改为 `https://localhost:9200`

常用配置（本地安全模式）：

- `ES_URL=https://localhost:9200`
- `ES_USERNAME=elastic`
- `ES_PASSWORD=<你的密码>`
- `ES_VERIFY_CERTS=false`（本地自签证书调试）
- `EMBED_MODEL=<Hugging Face 模型ID>`（可选；不填则用默认中文句向量，**换模型步骤见 §2.4 小节「替换本地 Embedding 模型的操作步骤」**）

如果你不想使用 `.env`，也可直接在终端临时设置后运行：

```bash
export ES_URL="https://localhost:9200"
export ES_USERNAME="elastic"
export ES_PASSWORD="你的密码"
export ES_VERIFY_CERTS="false"
python -m src.cli query --text "命名规范中常量和类名有什么要求"
```

### 4.3 启动 ES（如尚未启动）

```bash
ES_JAVA_OPTS="-Xms512m -Xmx512m" /Users/pengjian/tools/elasticsearch-8.15.3/bin/elasticsearch
```

---

## 5. 如何运行（基础命令）

### 5.0 CLI 子命令与参数说明（完整）

统一入口：`python -m src.cli <子命令> [选项]`。程序启动时会自动加载项目根目录 `.env`（见 4.2）。

#### 5.0.1 `ingest`：导入 / 更新知识库


| 参数          | 是否必填   | 默认值 / 行为                                      | 说明                                                                                                                                                                |
| ----------- | ------ | --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--input`   | **必填** | 无                                             | 待导入的**文件路径**或**目录路径**。目录会递归扫描，仅处理扩展名为 `.txt`、`.md`、`.pdf` 的文件。                                                                                                    |
| `--rebuild` | 可选     | 不传则为「增量模式」                                    | 布尔开关（出现即 `true`，**无需**写 `--rebuild true`）。**传入**时：若目标索引已存在则**先删除再导入**（全量重建）。**不传**时：**不删除**已有索引；若索引不存在则创建；写入时使用文档 ID `_id = chunk_uid`，相同 `chunk_uid` 会**覆盖**旧记录。 |
| `--index`   | 可选     | 使用 `ES_INDEX` 环境变量或 `config/es.yaml` 推导的默认索引名 | 指定写入的 Elasticsearch 索引名；成功写入后会登记到 `config/index_registry.json`。                                                                                                   |


`**--rebuild` 与增量入库的关系（重点）**

- **不传 `--rebuild`（推荐用于「追加新文档」）**  
  - 不会在导入前删除索引，适合在已有库上**继续增加**新文件或重新导入**同一批**文档。  
  - 同一 `chunk_uid` 相当于 upsert：**新写入覆盖旧写入**。  
  - **局限**：若你修改了正文、文件名（影响 `doc_id`）、或切块参数导致 `chunk_uid` 与旧数据不一致，旧 chunk **不会自动删除**，可能留下**孤儿 chunk**。需要「完全对齐当前文档集」时，请对该索引使用 `**--rebuild`**，或自行用 ES API 按 `doc_id` 删除后再导。
- **传入 `--rebuild`（推荐用于「换词典 / 换切块 / 换库内容」）**  
  - 删除目标索引（若存在）后重新创建映射并全量导入，保证索引内容与当前配置一致。

#### 5.0.2 `query`：混合检索查询


| 参数        | 是否必填   | 默认值 / 行为         | 说明                                                                                |
| --------- | ------ | ---------------- | --------------------------------------------------------------------------------- |
| `--text`  | **必填** | 无                | 用户问题或检索语句。                                                                        |
| `--index` | 可选     | 不填则查询**全部已注册索引** | 指定单个索引名，只在该索引中检索；不填时读取 `config/index_registry.json`，将多个索引用逗号拼接为一次 `search`（跨库检索）。 |


输出：JSON 数组，每项为一条候选 chunk（字段与 `src.retrieval.pipeline.Candidate` 一致，如 `chunk_uid`、`doc_id`、`content`、`dense_norm`、`bm25_norm`、`rule_score`、`final_score` 等）。

#### 5.0.3 `diagnose`：检索诊断（调参）

与 `query` 使用**同一套** dense / BM25 / rule 召回与融合逻辑，额外打印中间分数与过滤原因，便于排查「为何没进 TopK」「被哪条阈值挡掉」等。


| 参数             | 是否必填   | 默认值 / 行为  | 说明                                                                                                                       |
| -------------- | ------ | --------- | ------------------------------------------------------------------------------------------------------------------------ |
| `--text`       | **必填** | 无         | 查询文本。                                                                                                                    |
| `--index`      | 可选     | 同 `query` | 单索引或留空跨注册索引。                                                                                                             |
| `--top-detail` | 可选     | `20`      | 按**融合最终分数**从高到低排序后，只把前 **N** 条候选的明细写入 `top_detail`（便于阅读；**不等于** ES 每路召回的 topK，后者由 `config/app.yaml` 的 `retrieval` 配置决定）。 |


输出 JSON 主要字段说明：

- `query` / `expanded_query` / `q_terms_sample` / `q_focus`：查询侧预处理结果。  
- `search_index`：实际请求的 ES 索引（可为逗号拼接的多个索引）。  
- `weights` / `thresholds`：本次计算使用的融合权重与阈值（来自 `config/app.yaml`）。  
- `top_detail`：数组；每条含 `dense_raw`、`bm25_raw`、`rule_raw`（各路原始分）、`dense_norm`、`bm25_norm`、`rule_norm`（归一化后）、`final_score`、`dense_rank` / `bm25_rank`（在该路召回结果中的名次，未命中为 `0`）、`in_final`（是否与 `query` 子命令最终返回一致）、`filter_reason`（未进最终结果时的原因，如 `below_min_final_score`、`max_same_doc_results`、`not_in_final_topk_after_sort`）、`matched_focus`（与查询 focus 词命中交集）等。  
- `final_chunk_uids`：与 `query` 子命令当前实现下**一致的**最终 chunk 顺序列表。

#### 5.0.4 `build-dict`：从专业语料挖掘候选领域词（入库前可选）

用于**新领域知识库**：从一批 `txt` / `md` / `pdf` 中自动抽取高频关键词与英文类标识符，生成**候选词表**（每行一词）。默认会排除已在 `config/dictionaries/*.txt` 中出现过的词。产出文件需**人工审核**后，再合并进 `entities.txt` / `actions.txt` / `constraints.txt` / `focus_terms.txt` 等，最后 **`ingest --rebuild`** 才会让新词进入标签与 rule 通道。

实现见 `src/dict_mining/corpus_vocab.py`：跨文档聚合 **jieba TF-IDF**（`extract_tags`）分数，并轻量统计 **英文标识符**（如 `ThreadPoolExecutor`）；**不调用 ES**。PDF 仅做**原文抽取**（不使用 `ingest` 里针对示例手册的结构增强逻辑），以保持工具通用。

| 参数 | 是否必填 | 默认值 / 行为 | 说明 |
| --- | --- | --- | --- |
| `--input` | **必填** | 无 | 语料**文件或目录**（递归），类型与 `ingest` 一致：`.txt`、`.md`、`.pdf`。 |
| `--output` | **必填** | 无 | 输出文件路径（UTF-8，每行一词）。建议写到 `config/dictionaries/` 下新文件，例如 `mined_candidates.txt`，避免覆盖手工精修的主词典。 |
| `--top-n` | 可选 | `300` | 按综合得分排序后写入的前 N 个词。 |
| `--tags-per-doc` | 可选 | `120` | 每个文档参与 TF-IDF 抽取的上限条数；语料很长时可适当增大，耗时增加。 |
| `--min-chars` | 可选 | `2` | 词条最小长度。 |
| `--max-chars` | 可选 | `32` | 词条最大长度。 |
| `--no-exclude-existing` | 可选 | 默认**会**排除 | 传入后**不再**去掉已在 `config/dictionaries/*.txt` 中的词（用于全量重导词表等场景）。 |

示例：

```bash
python -m src.cli build-dict \
  --input path/to/domain_docs \
  --output config/dictionaries/mined_candidates.txt \
  --top-n 400
```

**词典 / `build-dict` 常见问答**

- **建立「领域词典」是不是必须的？**  
  **不必须。** 系统自带 `config/dictionaries/*.txt` 即可跑通入库与检索；**Dense + BM25** 不依赖你额外建词典。领域词典的价值在于：让 **`tagger` 抽到的结构化标签更准**、**`focus_terms` 在 rule 路里更好压制相邻章节噪声**。新领域、专有名词多时，**手工维护**或 **先用 `build-dict` 再人工筛选** 会明显提升可解释性与稳定性；语料简单、通用检索够用时可不扩展。

- **在整个环节里起什么作用？**  
  1）**入库**：词典参与 `src/ingest/tagger.py` 的标签与 `content_enriched`，再进向量与 ES 字段。  
  2）**检索**：`src/retrieval/pipeline.py` 用 query 与文档上的标签做 **rule 分**，与 dense、BM25 融合。  
  因此词典是 **「增强特征 + 融合打分」**，不是「没有词典就不能建库」。

- **上面用什么工具解决「从专业文件提炼词表」？**  
  工程内实现为 **`python -m src.cli build-dict`**（`src/dict_mining/corpus_vocab.py`）：**Python 3** + **`jieba.analyse.extract_tags`（TF-IDF 关键词）** + **`pypdf.PdfReader`（PDF 文本抽取）** + **正则**匹配英文类标识符；**不依赖 Elasticsearch**。产出文件需人审后合并进现有 `*.txt` 词典，再 **`ingest --rebuild`**。

### 5.1 导入知识库

```bash
python -m src.cli ingest --input data/raw --rebuild
```

可选：指定索引（推荐多用户/多库场景）

```bash
python -m src.cli ingest --input data/raw --rebuild --index kb_user_a_docs
```

**仅增量追加（不删库）示例**：不向命令行传入 `--rebuild`。

```bash
python -m src.cli ingest --input path/to/new_folder --index kb_user_a_docs
```

### 5.2 语义检索

```bash
python -m src.cli query --text "命名规范中常量和类名有什么要求"
```

可选：指定查询索引

```bash
python -m src.cli query --text "线程池创建有哪些推荐方式" --index kb_alibaba_java_manual
```

### 5.3 检索诊断

```bash
python -m src.cli diagnose --text "类名与常量命名有哪些规范" --index kb_alibaba_java_manual
```

自定义明细条数：

```bash
python -m src.cli diagnose --text "线程池" --top-detail 30
```

---

## 6. 如何让用户提供测试文件并导入

### 6.1 用户提供文件方式

- 把待测文件放到一个目录，例如 `example/` 或 `data/raw/`
- 支持格式：`txt`、`md`、`pdf`

### 6.2 导入步骤

```bash
# 以 example 目录为例，重建索引并导入
python -m src.cli ingest --input example --rebuild
```

更推荐按文件+索引导入（避免不同知识库互相覆盖）：

```bash
python -m src.cli ingest --input "example/阿里巴巴Java开发手册.pdf" --rebuild --index "kb_alibaba_java_manual"
```

### 6.3 校验是否导入成功

```bash
curl -sk -u "elastic:你的密码" "https://localhost:9200/kb_chunks_v1/_count?pretty"
```

看到 `count > 0` 即表示导入成功。

索引注册说明：

- 系统会自动维护 `config/index_registry.json`
- 记录所有通过程序创建/写入过的索引
- 重启后不会丢失

---

## 7. 如何评测效果

### 7.1 自动评测（推荐）

```bash
python example/eval_demo.py
```

脚本输出：

- 关键词通道命中率（严格）
- 语义通道命中率（宽松）
- 融合通道命中率（关键词或语义）

可调语义阈值：

```bash
export EVAL_SEMANTIC_THRESHOLD=0.60
python example/eval_demo.py
```

### 7.2 一键演示（入库 + 查询 + count）

```bash
bash example/run_demo.sh
```

---

## 7.3 提升准确率的额外步骤（推荐执行）

以下步骤不是“必须才能运行”，但对效果提升非常关键，建议在每次引入新领域文档时都执行：

1. **补充领域词典（推荐流程）**
   - **自动挖掘（可选）**：对原始专业语料执行 **`build-dict`**（见 **§5.0.4**），得到 `mined_candidates.txt` 等候选文件。
   - **人工筛选**：删除泛词、错词，按语义归类。
   - **写入正式词典**：合并进 `config/dictionaries/entities.txt`、`actions.txt`、`constraints.txt`；强判别术语放入 `focus_terms.txt`（如命名规范、`ThreadPoolExecutor` 等）。
2. **重建目标索引**  
   词典或规则改动后，必须 **`ingest --rebuild`**，新标签与 `content_enriched` 才会写入 ES，检索侧 rule 与向量才同步更新。
3. **用专项问题做回归测试**  
   执行 `python example/test_case_demo.py`、`python example/eval_demo.py` 等，重点看 Top1 / Top2 与融合命中率；必要时用 `diagnose` 看分数拆解。
4. **按领域调权重**  
   在 `config/app.yaml` 调整 `weights.dense`、`weights.bm25`、`weights.rule` 与 `thresholds.min_final_score`；规则/表格型文档通常可适当提高 `bm25` 与 `rule` 占比。
5. **必要时分索引管理**  
   不同领域文档建议用不同索引，避免跨域噪声；查询时可指定 `--index`，或不指定时跨所有注册索引查询。

---

## 8. 如何测试（测试用例）

### 8.1 示例测试用例脚本

```bash
python example/test_case_demo.py
```

该脚本会验证：

- 检索结果不为空
- Top1/Top2 是否命中“利益冲突、礼品、备案、上交”等关键词

### 8.2 集成测试（unittest）

```bash
export RUN_ES_INTEGRATION_TEST=1
python -m unittest tests/test_knowledge_base_integration.py
```

---

## 9. 日志与调试

- 全流程关键步骤均有中文日志
- 控制台 + 文件双输出
- 日志文件：`logs/app.log`

关键排查模块：

- `src/cli.py`：入库 / 查询 / **诊断（`diagnose`）** / **领域词挖掘（`build-dict`）**主流程
- `src/dict_mining/corpus_vocab.py`：从语料生成词典候选词
- `src/common/es_client.py`：ES 连接认证与 TLS
- `src/ingest/chunker.py`：切块行为
- `src/ingest/tagger.py`：规则标签抽取
- `src/ingest/embedder.py`：向量编码
- `src/retrieval/pipeline.py`：融合召回与重排

---

## 9.1 常见连接问题（快速排查）

### 问题 1：`Remote end closed connection without response`

通常是协议或认证不匹配（例如 ES 实际是 `https+认证`，但程序用 `http+无认证`）。

处理方式：

```bash
export ES_URL="https://localhost:9200"
export ES_USERNAME="elastic"
export ES_PASSWORD="你的密码"
export ES_VERIFY_CERTS="false"
```

### 问题 2：`missing authentication credentials`

说明 ES 开启了认证，但未提供账号密码或 API Key。

处理方式：

- 配置 `ES_USERNAME` + `ES_PASSWORD`
- 或配置 `ES_API_KEY`

### 问题 3：`CERTIFICATE_VERIFY_FAILED`

说明 HTTPS 证书校验失败（本地自签证书常见）。

处理方式（仅本地调试）：

```bash
export ES_VERIFY_CERTS="false"
```

---

## 10. 项目总结

这个工程本质上是一个**本地可部署的中文知识库检索底座**，解决“文档可导入、可检索、可评测、可调优”的完整闭环问题：

- 能导入真实业务文件（含 PDF）
- 能在本地 ES 做语义检索与混合检索
- 能通过自动脚本复现评测结果
- 能通过日志定位问题并持续调参优化

