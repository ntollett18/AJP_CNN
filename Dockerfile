FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# non-root user
RUN useradd -m -u 1000 appuser
WORKDIR /app

# install deps first (cache-friendly)
COPY requirements.lock.txt .
RUN python -m pip install --upgrade pip wheel setuptools && \
    if [ -s requirements.lock.txt ]; then pip install -r requirements.lock.txt; fi

# now add your project
COPY . .

USER appuser
# default entrypoint; override as needed at `docker run`
CMD ["python", "AJP_ResNets.py"]
