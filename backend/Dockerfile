FROM python:3.11-slim

WORKDIR /app

# Core dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# ML dependencies (sentence-transformers + torch CPU) — installed separately
# to keep the core image fast. Requires --extra-index-url for CPU-only torch.
# Mount or extend this image in production to add ML features:
#   pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
#       -r /app/requirements-ml.txt
COPY requirements-ml.txt /app/requirements-ml.txt

COPY app /app/app
COPY tests /app/tests

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
