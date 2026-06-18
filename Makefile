.PHONY: help install install-dev download ingest train export eval serve test lint fmt typecheck clean

# ── Default ───────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  legal-adaptive-rag"
	@echo "  ────────────────────────────────────────────────"
	@echo "  setup"
	@echo "    install        Install package + dependencies"
	@echo "    install-dev    Install with dev tools (ruff, mypy, pytest)"
	@echo "    hooks          Install pre-commit hooks"
	@echo ""
	@echo "  data"
	@echo "    download       Download CUAD + ACORD from HuggingFace"
	@echo "    ingest         Parse + chunk + index contract PDFs"
	@echo ""
	@echo "  classifier"
	@echo "    train          Fine-tune DeBERTa-v3-small on legal queries"
	@echo "    export         Export trained model to ONNX INT8"
	@echo ""
	@echo "  evaluation"
	@echo "    eval           Run retrieval + faithfulness metrics"
	@echo "    serve          Launch Streamlit evaluation dashboard"
	@echo ""
	@echo "  quality"
	@echo "    test           Run test suite with coverage"
	@echo "    lint           Ruff lint check"
	@echo "    fmt            Ruff format (auto-fix)"
	@echo "    typecheck      Mypy strict type check"
	@echo "    check          lint + typecheck + test (CI gate)"
	@echo ""
	@echo "    clean          Remove build artefacts and caches"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

hooks:
	pre-commit install

# ── Data ──────────────────────────────────────────────────────────────────────
download:
	lar-download --output-dir data/raw

build-dataset:
	python scripts/build_labeled_dataset.py

inspect-dataset:
	python scripts/build_labeled_dataset.py --inspect

# Usage: make ingest CONTRACTS_DIR=path/to/pdfs PARSER=pdfplumber
CONTRACTS_DIR ?= data/raw/contracts
PARSER        ?= pdfplumber

ingest:
	lar-ingest \
		--contracts-dir $(CONTRACTS_DIR) \
		--parser $(PARSER) \
		--output-dir data/processed \
		--index-dir data/index

# ── Classifier ────────────────────────────────────────────────────────────────
train:
	lar-train --config configs/classifier_config.yaml

export:
	lar-export \
		--checkpoint outputs/checkpoints/best \
		--output-dir outputs/export

# ── Evaluation ────────────────────────────────────────────────────────────────
eval:
	lar-eval \
		--config configs/pipeline_config.yaml \
		--output-dir outputs/evaluation

serve:
	streamlit run src/legal_rag/evaluation/dashboard.py \
		--server.port 8501

# ── Quality ───────────────────────────────────────────────────────────────────
test:
	pytest

lint:
	ruff check src/ tests/

fmt:
	ruff check --fix src/ tests/
	ruff format src/ tests/

typecheck:
	mypy src/

check: lint typecheck test

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info"  -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -f coverage.xml .coverage
	@echo "clean done"
