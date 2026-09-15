PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: setup verify world world-smoke stub graph api ui clean-generated

setup:
	python3 -m venv .venv
	-chflags -R nohidden .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	PRE_COMMIT_HOME=.cache/pre-commit .venv/bin/pre-commit install

verify:
	@if command -v chflags >/dev/null 2>&1; then chflags -R nohidden .venv; fi
	$(PYTHON) -m pytest -q

world:
	$(PYTHON) -m crimenet.synth.world --profile full --seed 260903

world-smoke:
	$(PYTHON) -m crimenet.synth.world --profile smoke --seed 260903

stub:
	PYTHONPATH=src $(PYTHON) scripts/build_stub_run.py

graph:
	@test -n "$(RUN)" || (echo "Usage: make graph RUN=data/runs/<run_id>" && exit 2)
	PYTHONPATH=src $(PYTHON) scripts/run_graph.py --run-dir "$(RUN)"

api:
	$(PYTHON) -m uvicorn crimenet.api.main:app --host 127.0.0.1 --port 8000 --reload

ui:
	python3 -m http.server 5173 --bind 127.0.0.1 -d dist

clean-generated:
	@echo "Generated runs are retained by default. Remove a specific run manually after review."
