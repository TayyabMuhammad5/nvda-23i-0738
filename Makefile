.PHONY: test train up down logs

test:
	docker compose exec -T nvda-api pytest -v

train:
	docker compose exec -T nvda-api python scripts/train.py --dataset /data/nvda.csv --model-dir /evidence/models --mlflow-uri http://mlflow:5000 --dvc-rev v2

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f nvda-api
