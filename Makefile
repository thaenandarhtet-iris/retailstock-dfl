PYTHON ?= .venv/bin/python
RETAILSTOCK_PYTHON ?= ../retailstock-demand-forecaster/venv/bin/python

.PHONY: results prophet test demo

# Every number in the README, from train.csv and the committed Prophet forecasts
results:
	$(PYTHON) -m src.baseline
	$(PYTHON) -m src.two_stage
	$(PYTHON) -m src.decision_focused
	$(PYTHON) -m src.results
	$(PYTHON) -m src.readme_tables
	$(PYTHON) -m src.export_demo

# Rolling Prophet refits; needs an environment with prophet and joblib (RetailStock's)
prophet:
	$(RETAILSTOCK_PYTHON) -m scripts.prophet_weekly

test:
	$(PYTHON) -m pytest

demo:
	$(PYTHON) demo/app.py
