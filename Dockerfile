FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# base tools + add deadsnakes repo for Python 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
      software-properties-common ca-certificates curl git build-essential && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt-get update && apt-get install -y --no-install-recommends \
      python3.11 python3.11-venv python3.11-distutils && \
    rm -rf /var/lib/apt/lists/*

# install pip for Python 3.11 (pip tied to 3.11)
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11 -

WORKDIR /app

# + GUI/runtime libs OpenCV needs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ffmpeg \
 && rm -rf /var/lib/apt/lists/*

# install PyTorch CUDA 12.8 wheels (omit +cu128 in the version string!)
# NOTE: don't also list torch/vision/audio in requirements.txt
COPY requirements.txt .
RUN python3.11 -m pip install --upgrade pip wheel setuptools && \
    python3.11 -m pip install \
      torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    if [ -s requirements.txt ]; then python3.11 -m pip install -r requirements.txt; fi

COPY . .
# (optional) drop privileges at runtime
RUN useradd -m -u 1000 appuser
USER appuser

CMD ["python3.11", "AJP_ResNets.py"]
