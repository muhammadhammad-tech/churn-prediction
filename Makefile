export PYTHONPATH := src:.

.PHONY: install compare train predict test lint serve docker

install:
	pip install -r requirements-dev.txt

compare:      ## model selection experiment (5-fold CV, ~5 min)
	python scripts/compare_models.py

train:        ## train production model -> models/
	python -m churn.train --data data/train.csv

predict:      ## batch-score test.csv -> reports/predictions.csv
	python -m churn.predict --data data/test.csv

test:
	pytest -v

lint:
	ruff check . && ruff format --check .

serve:        ## local API at http://localhost:8000/docs
	uvicorn app.main:app --reload

docker:
	docker build -t churn-api . && docker run -p 8080:8080 churn-api
