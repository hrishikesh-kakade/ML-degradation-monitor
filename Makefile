.PHONY: install train demo backend frontend build test
install:
	pip install -r requirements.txt
	cd frontend && npm install
train:            # real Kaggle data in data/raw/train.csv
	python -m mlmon.pipeline --data data/raw/train.csv
demo:             # offline synthetic stand-in (not the Kaggle data)
	python -m mlmon.pipeline --synthetic --customers 3000 --fast
backend:
	uvicorn backend.app.main:app --reload --port 8000
frontend:
	cd frontend && npm run dev
build:            # React build; FastAPI then serves it on :8000
	cd frontend && npm run build
test:
	pytest -q
