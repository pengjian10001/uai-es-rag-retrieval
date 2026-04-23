#!/usr/bin/env bash
set -euo pipefail

# ==============================
# 本地 PDF 知识库一键演示脚本
# 功能：
# 1) 设置 ES 连接参数
# 2) 执行 PDF 入库（重建索引）
# 3) 执行三条示例查询
# ==============================

# 工程根目录（脚本位于 example 目录下）
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# 激活虚拟环境
if [ ! -d ".venv" ]; then
  echo "[错误] 未找到 .venv，请先执行 python3 -m venv .venv 并安装依赖。"
  exit 1
fi
source .venv/bin/activate

# 读取 ES 密码：优先使用已有环境变量 ES_PASSWORD，否则要求输入
if [ -z "${ES_PASSWORD:-}" ]; then
  read -r -s -p "请输入 ES_PASSWORD（elastic 用户密码）: " ES_PASSWORD
  echo
fi

# 设置默认环境变量（如外部已设置则不覆盖）
export ES_URL="${ES_URL:-https://localhost:9200}"
export ES_USERNAME="${ES_USERNAME:-elastic}"
export ES_PASSWORD="${ES_PASSWORD}"
export ES_VERIFY_CERTS="${ES_VERIFY_CERTS:-false}"
export LOG_LEVEL="${LOG_LEVEL:-INFO}"
export DEMO_INDEX="${DEMO_INDEX:-kb_alibaba_java_manual}"
export DEMO_FILE="${DEMO_FILE:-example/阿里巴巴Java开发手册.pdf}"

echo "========================================"
echo "步骤 1/3：导入 PDF 到 ES（重建索引）"
echo "========================================"
python -m src.cli ingest --input "${DEMO_FILE}" --rebuild --index "${DEMO_INDEX}"

echo
echo "========================================"
echo "步骤 2/3：执行示例查询"
echo "========================================"

echo
echo "[查询 1] equals 比较时应避免什么写法"
python -m src.cli query --text "equals 比较时应避免什么写法" --index "${DEMO_INDEX}"

echo
echo "[查询 2] 线程池创建有哪些推荐方式"
python -m src.cli query --text "线程池创建有哪些推荐方式" --index "${DEMO_INDEX}"

echo
echo "[查询 3] 命名规范中常量和类名有什么要求"
python -m src.cli query --text "命名规范中常量和类名有什么要求" --index "${DEMO_INDEX}"

echo
echo "========================================"
echo "步骤 3/3：输出索引文档数量"
echo "========================================"
curl -sk -u "${ES_USERNAME}:${ES_PASSWORD}" "${ES_URL}/${DEMO_INDEX}/_count?pretty"

echo
echo "演示完成。详细日志见 logs/app.log"
