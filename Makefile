.PHONY: run test install

run:
	cd $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST)))) && \
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8080

test:
	pytest tests/ -v

install:
	pip install fastapi uvicorn python-multipart httpx pydantic sqlalchemy \
	    python-jose passlib pdfplumber Pillow tenacity pytest pytest-asyncio \
	    --break-system-packages -q
