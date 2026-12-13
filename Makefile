PY ?= python

.PHONY: help test figure sim paper clean
help:
	@echo "make test    - CPU unit/correctness tests (~1-2 min)"
	@echo "make figure  - ONE command: paper figures + all report tables from results/ (same as ./reproduce.sh)"
	@echo "make sim     - rerun the controller simulator sweep on CPU into build/sim (~minutes)"
	@echo "make paper   - build paper/main.pdf (needs a LaTeX install)"

test:
	$(PY) -m pytest -q tests

figure:
	PYTHON=$(PY) bash reproduce.sh

sim:
	$(PY) scripts/simulate.py --out build/sim

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex   # main.bbl is committed

clean:
	rm -rf build paper/*.aux paper/*.log paper/*.blg paper/*.out
