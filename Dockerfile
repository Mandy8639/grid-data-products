# Grid Data Products platform - the whole stack in one container:
# medallion pipeline + catalog + triage + AI layer (RAG over the gold
# products) + knowledge graph, served by FastAPI.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY grid_data_products/ grid_data_products/
COPY contracts/ contracts/
COPY registry/ registry/

ENV GRID_DATA_ROOT=/data/platform
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "uvicorn", "grid_data_products.api:app", "--host", "0.0.0.0", "--port", "8000"]
