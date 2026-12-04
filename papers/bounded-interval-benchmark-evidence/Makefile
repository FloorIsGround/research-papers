PYTHON ?= python3
LATEXMK ?= latexmk

.PHONY: all analyze pdf verify clean reproduce

all: reproduce

analyze:
	$(PYTHON) scripts/analyze_benchmarks.py

pdf: analyze
	cd paper && $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

verify:
	$(PYTHON) scripts/verify_reproduction.py

reproduce: pdf verify

clean:
	cd paper && $(LATEXMK) -C && rm -f main.bbl main.blg main.run.xml
