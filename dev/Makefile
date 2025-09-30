.PHONY: train up down test lint

train:
	python src/models/baseline_mf.py

up:
	docker-compose up --build

down:
	docker-compose down

test:
	pytest --maxfail=1 --disable-warnings -q

lint:
	flake8 .
