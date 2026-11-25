# Every target is phony (none produces a file of its own name). Keep this list
# as the single declaration -- per-target .PHONY lines further down drifted out
# of sync with the targets they were meant to cover.
.PHONY: help install test test-fast test-cov lint format \
        clean clean-outputs clean-all \
        run-ui run-mcp run-canvas-mcp prusa-login \
        docker-up docker-down docker-restart \
        docker-rebuild docker-rebuild-chatbot docker-rebuild-prusa \
        docker-rebuild-canvas \
        mmore-rebuild mmore-image-info test-mmore-live \
        mmore-eval-up mmore-eval-down mmore-eval-rebuild \
        mmore-eval-logs mmore-eval-status mmore-eval-run \
        mmore-index mmore-index-eval mmore-index-verify \
        docs docs-api docs-watch docs-serve docs-clean install-docs \
        check-all

help:  ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# Installs dependencies at the versions uv.lock pins, into $(PYTHON). --locked
# refuses a lock that is out of date with pyproject.toml: run `uv lock` first.
# $(1) are the extras; the project itself goes in editable. The exported list
# is kept in build/ (ignored by git) and rewritten on every run.
PYTHON ?= $(shell command -v python)
LOCKED_REQUIREMENTS := build/locked-requirements.txt
define install-locked
	@mkdir -p build
	uv export --locked --no-emit-project $(1) --format requirements.txt -o $(LOCKED_REQUIREMENTS)
	uv pip install --python "$(PYTHON)" -r $(LOCKED_REQUIREMENTS)
	uv pip install --python "$(PYTHON)" --no-deps -e .
endef

install:  ## Install the locked dependencies (dev tooling, test runner, STEP export)
	$(call install-locked,--extra dev --extra test --extra cad)

test:  ## Run all tests
	pytest

test-fast:  ## Run only fast tests (skip slow integration tests)
	pytest -m "not slow"

test-cov:  ## Run tests with coverage report
	pytest --cov=src --cov-report=html --cov-report=term-missing
	@echo "Coverage report: htmlcov/index.html"

lint:  ## Check code quality with ruff and mypy
	ruff check .
	ruff format --check .
	mypy .

format:  ## Format code with ruff
	ruff format .
	ruff check --fix .

clean:  ## Clean cache and build files
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name "*.pyo" -delete 2>/dev/null || true

clean-outputs:  ## Clean all files in the outputs folder
	rm -rf outputs/*
	@echo "✓ Outputs folder cleaned"

# There is deliberately no clean-results target. The only results tree is
# benchmarks/evaluations/results/, ~103 MB of extracted grid data behind the
# JMD figures and tables, and it is gitignored — an rm -rf there is not
# recoverable. Delete specific run directories by hand instead.
clean-all: clean clean-outputs  ## Clean everything (cache and outputs)
	@echo "✓ Full cleanup complete"

run-ui:  ## Start the Streamlit UI
	streamlit run src/ui/streamlit_app.py

run-mcp:  ## Start the standalone Prusa MCP server
	./services/prusa_mcp_server/run.sh

run-canvas-mcp:  ## Start the standalone Excalidraw canvas MCP server
	./services/excalidraw_mcp_server/run.sh

prusa-login:  ## Authenticate prusa-mcp with Prusa Account (OAuth2 PKCE) — writes to ./data/prusa_tokens.json
	@mkdir -p ./data
	@PRUSA_TOKEN_FILE=./data/prusa_tokens.json \
		uvx --from 'git+https://github.com/gioelemo/prusa-mcp.git' prusa-mcp login
	@chmod 600 ./data/prusa_tokens.json
	@echo "✓ Prusa tokens saved to ./data/prusa_tokens.json"

docker-up:  ## Start Docker services and host service
	@echo "Starting host service in background..."
	@pkill -f "python.*host_service.py" 2>/dev/null || true
	@nohup python services/host_service.py > /tmp/host_service.log 2>&1 &
	@sleep 1
	@if curl -s http://localhost:9999/ > /dev/null 2>&1; then \
		echo "✓ Host service running on http://localhost:9999"; \
	else \
		echo "⚠ Host service may have failed to start. Check /tmp/host_service.log"; \
	fi
	./docker-compose-wrapper.sh up -d

docker-down:  ## Stop Docker services and host service
	./docker-compose-wrapper.sh down
	@echo "Stopping host service..."
	@pkill -f "python.*host_service.py" 2>/dev/null || true
	@echo "✓ Host service stopped"

docker-rebuild:  ## Rebuild and restart all Docker services
	./docker-compose-wrapper.sh down
	./docker-compose-wrapper.sh up -d --build

docker-rebuild-chatbot:  ## Rebuild only the chatbot service
	./docker-compose-wrapper.sh up -d --build chatbot

# `compose pull` is a no-op here: the service runs the derived image
# engiai-mmore:local (pull_policy: never), so pull reports "Skipped" and
# nothing changes. The upstream base is a build arg, so refreshing it means
# rebuilding with --pull, which re-resolves MMORE_BASE_IMAGE from MMORE_IMAGE.
mmore-rebuild:  ## Rebuild the derived MMORE image from the pinned upstream base and restart
	./docker-compose-wrapper.sh build --pull mmore-rag-service
	./docker-compose-wrapper.sh up -d mmore-rag-service

docker-rebuild-prusa:  ## Rebuild only the Prusa MCP server
	./docker-compose-wrapper.sh up -d --build prusa-mcp-server

docker-rebuild-canvas:  ## Rebuild only the Excalidraw canvas MCP server
	./docker-compose-wrapper.sh up -d --build excalidraw-mcp-server

docker-restart:  ## Restart Docker services without rebuilding
	./docker-compose-wrapper.sh restart

# MMORE RAG Evaluation (runs in parallel with main services)
#
# The eval service lives in docker-compose.yml behind the `eval` profile, but
# runs under its OWN compose project. That isolation is deliberate: with a
# shared project, `make docker-down` would act on every service in the file
# regardless of active profiles and kill a running multi-hour evaluation.
#
# Goes through the wrapper, not `docker compose` directly: the wrapper creates
# data/mmore/... and touches the mmore.db files. Docker replaces a missing
# bind-mount source with a *directory*, so on a fresh checkout a bare
# `docker compose up mmore-rag-eval` would put a directory where Milvus Lite
# expects its database file, and the service would fail to start.
MMORE_EVAL := ./docker-compose-wrapper.sh -p engiai-mmore-eval --profile eval

mmore-eval-up:  ## Start MMORE RAG service for evaluation (port 8001)
	$(MMORE_EVAL) up -d mmore-rag-eval

mmore-eval-down:  ## Stop MMORE RAG evaluation service
	$(MMORE_EVAL) down

mmore-eval-rebuild:  ## Rebuild the derived MMORE image and restart the evaluation service
	$(MMORE_EVAL) build --pull mmore-rag-eval
	$(MMORE_EVAL) up -d mmore-rag-eval

mmore-eval-logs:  ## Show logs for MMORE RAG evaluation service
	$(MMORE_EVAL) logs -f mmore-rag-eval

mmore-eval-status:  ## Show status of MMORE RAG evaluation service
	$(MMORE_EVAL) ps

mmore-eval-run:  ## Run evaluation with MMORE eval service (uses port 8001). Usage: make mmore-eval-run ARGS="--problem beams2d --samples 1"
	MMORE_RAG_URL=http://localhost:8001 python benchmarks/evaluations/evaluate_agent.py --mmore $(ARGS)

mmore-index:  ## Build/refresh the RAG index on the main service (port 8000)
	python scripts/build_mmore_index.py --verify

mmore-index-eval:  ## Build/refresh the RAG index on the eval service (port 8001)
	MMORE_RAG_URL=http://localhost:8001 python scripts/build_mmore_index.py --verify

mmore-index-verify:  ## Assert the eval-critical documents are indexed and answerable
	python scripts/build_mmore_index.py --verify-only

mmore-image-info:  ## Show the pinned MMORE image's digest and architectures
	docker buildx imagetools inspect $${MMORE_IMAGE:-ghcr.io/epflight/mmore:sha-349ef06-cpu}

test-mmore-live:  ## Run the live MMORE contract test (requires a running service)
	MMORE_LIVE_TESTS=true pytest tests/integration/test_mmore_live.py -v

docs:  ## Build the documentation (regenerates docs/source/api/*.rst)
	python docs/generate_api_docs.py
	cd docs && $(MAKE) dirhtml

docs-api:  ## Generate API documentation from source code
	python docs/generate_api_docs.py

docs-watch:  ## Build docs and rebuild on change (recommended for development)
	python docs/generate_api_docs.py
	sphinx-autobuild -b dirhtml docs/source docs/build/dirhtml

# Port 8001 collides with the mmore-rag-eval service (docker-compose.yml:128).
# Stop that service, or override: make docs-serve DOCS_PORT=8002
DOCS_PORT ?= 8001
docs-serve:  ## Serve the built docs locally (DOCS_PORT, default 8001)
	cd docs/build/dirhtml && python -m http.server $(DOCS_PORT)

docs-clean:  ## Clean documentation build files
	cd docs && $(MAKE) clean

install-docs:  ## Install the locked documentation dependencies
	$(call install-locked,--extra docs)

check-all: lint test  ## Run all checks (lint + test)
	@echo "\n✓ All checks passed!"
