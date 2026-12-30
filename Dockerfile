FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

ENV OPENBLAS_NUM_THREADS=1
ENV MPLBACKEND=Agg

RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python -m pip install --no-cache-dir -e ".[test]" && \
    python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    python build_cpp.py

CMD ["python", "-m", "pytest", "-v"]
