.PHONY: all test experiments report
all: test experiments report

test:
	python3 -m pytest -q

experiments:
	python3 scripts/run_experiments.py

report:
	python3 scripts/report.py
