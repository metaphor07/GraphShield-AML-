.PHONY: setup verify test api real
setup:
	python -m pip install -r requirements.txt
	python -m pip install -e .
verify:
	python scripts/run_all.py --mode synthetic
real:
	python scripts/run_all.py --mode real --data-dir data/raw/elliptic
api:
	uvicorn graphshield.serving.api:app --reload

test:
	pytest -q
