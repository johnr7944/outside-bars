# Algo container. IB Gateway runs in its OWN container (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install deps first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code
COPY algotrader/ ./algotrader/
COPY run_backtest.py .

# Non-root user
RUN useradd -m trader && chown -R trader:trader /app
USER trader

# Default: production loop. Stays DRY_RUN unless ALLOW_LIVE_ORDERS=true is set.
CMD ["python", "-m", "algotrader.run", "--loop"]
