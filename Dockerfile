FROM python:3.12-slim
WORKDIR /app
# CPU-only torch keeps the image small; for NVIDIA GPUs use a CUDA base image and the default torch wheel.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY loop loop
COPY scripts scripts
COPY web web
EXPOSE 8048
CMD ["python", "-m", "loop.runner"]
