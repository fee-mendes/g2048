# Stage 1: the Rust game worker.
FROM rust:1.92-slim AS worker
WORKDIR /src
COPY worker-rs/Cargo.toml worker-rs/Cargo.lock* ./
COPY worker-rs/src src
RUN cargo build --release

# Stage 2: the Python main process (dashboard, Laya, metrics) + the worker binary.
FROM python:3.12-slim
WORKDIR /app
# CPU-only torch by default (small image). For an NVIDIA GPU build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126
# (the CUDA wheels bundle the CUDA runtime; the host needs the NVIDIA driver + container toolkit).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY loop loop
COPY scripts scripts
COPY web web
COPY --from=worker /src/target/release/g2048-worker worker-rs/target/release/g2048-worker
EXPOSE 8048
CMD ["python", "-m", "loop.runner"]
