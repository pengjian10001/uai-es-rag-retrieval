.PHONY: ingest query

ingest:
	python -m src.cli ingest --input data/raw --rebuild

query:
	python -m src.cli query --text "v4.0 发布失败怎么回滚"
