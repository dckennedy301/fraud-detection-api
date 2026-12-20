.PHONY: install lint format test data train train-basic train-synthetic challenger review promote charts simulate serve mlflow docker-build check up down logs site

install:            ## Install all dependencies (runtime + training + dev) and git hooks
	uv sync --extra train --extra server
	uv run pre-commit install

lint:               ## Check code style
	uv run ruff check .
	uv run ruff format --check .

format:             ## Auto-fix code style
	uv run ruff check --fix .
	uv run ruff format .

test:               ## Run tests with coverage
	uv run pytest --cov=fraud_detection --cov-report=term-missing

data:               ## Build data/processed/ from the PaySim CSV in data/raw/ (download it from Kaggle)
	uv run python -m fraud_detection.data

train:              ## Train the full model (payment + recipient history) into models/
	uv run python -m fraud_detection.train

train-basic:        ## Train the payment-only model (the first champion) into models/
	uv run python -m fraud_detection.train --features basic

train-synthetic:    ## Train on generated data (smoke tests, CI)
	uv run python -m fraud_detection.train --synthetic

challenger:         ## Train a challenger into models/challenger (ARGS=--features basic for the small one)
	uv run python -m fraud_detection.train --challenger $(ARGS)

review:             ## Compare the challenger with the live model (writes review.json)
	uv run python -m fraud_detection.compare

promote:            ## Make the challenger live if it passed every check (old model archived)
	uv run python -m fraud_detection.compare --promote

charts:             ## Redraw the README chart images from models/report.json
	uv run python -m fraud_detection.charts

simulate:           ## Fill a local monitoring database with simulated traffic
	MONITORING_DB=monitoring.db uv run python -m fraud_detection.simulate

serve:              ## Run the API locally with auto-reload
	uv run uvicorn fraud_detection.api:app --reload

mlflow:             ## Open the MLflow experiment tracking UI on :5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-build:       ## Build the API image (needs a trained model in models/)
	docker build -t fraud-detection-api .

check: lint test    ## Everything CI runs before building

up:                 ## Run the API and the daily job on this PC in Docker, API on 127.0.0.1:8001
	docker compose up -d --build

down:               ## Stop the containers
	docker compose down

logs:               ## Follow the containers' logs
	docker compose logs -f

# Public URL of the API (Tailscale Funnel on this PC, port 8443). Override: make site API_URL=...
API_URL ?= https://srv-diag.tailfab441.ts.net:8443/
# The running API, for the offline snapshots the static site carries.
LOCAL_API ?= http://127.0.0.1:8001
SITE_TAR = fraud-detection-website-$(shell date +%F).tar.gz

site:               ## Build the static pages for fraud.dckennedy.co.za (Elitehost) as a .tar.gz
	rm -rf dist/site && mkdir -p dist/site
	for page in index.html monitoring.html; do \
		sed 's#<meta name="api-base" content="" />#<meta name="api-base" content="$(API_URL)" />#' \
			src/fraud_detection/static/$$page > dist/site/$$page && \
		grep -q 'content="$(API_URL)"' dist/site/$$page || exit 1; \
	done
	cp src/fraud_detection/static/favicon.ico src/fraud_detection/static/logo.png \
		src/fraud_detection/static/base.css src/fraud_detection/static/charts.js models/report.json dist/site/
	uv run python deploy/save_snapshots.py $(LOCAL_API) dist/site
	cp deploy/htaccess dist/site/.htaccess
	tar -czf dist/$(SITE_TAR) -C dist/site .
	@echo "Built dist/$(SITE_TAR) (API: $(API_URL))"
