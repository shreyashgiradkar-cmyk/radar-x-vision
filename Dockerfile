FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    KMP_BLOCKTIME=0 \
    OMP_WAIT_POLICY=PASSIVE \
    MPLBACKEND=Agg

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so image stays lean and builds quickly
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt \
    && pip uninstall -y opencv-python opencv-contrib-python || true \
    && pip install --no-cache-dir --force-reinstall opencv-python-headless>=4.9.0

COPY . .

EXPOSE 8080

CMD ["python", "web_server.py", "--no-browser", "--host", "0.0.0.0", "--source", "demo-multi"]
