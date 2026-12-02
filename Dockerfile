# Stage 1: the Rust game worker.
FROM rust:1.92-slim AS worker
WORKDIR /src
COPY worker-rs/Cargo.toml worker-rs/Cargo.lock* ./
COPY worker-rs/src src
# The arena dashboard page is compiled into the arena binary.
COPY web/arena.html /web/arena.html
RUN cargo build --release

# The 65536 player and its dashboard alone, all knowledge in ScyllaDB (no Python):
#   docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml --profile arena up -d arena
FROM debian:trixie-slim AS arena
COPY --from=worker /src/target/release/arena /usr/local/bin/arena
EXPOSE 8048
CMD ["arena"]

# Stage 2: the Python main process (dashboard, metrics, Python worker) + the Rust worker binary.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY loop loop
COPY scripts scripts
COPY web web
COPY --from=worker /src/target/release/g2048-worker worker-rs/target/release/g2048-worker
EXPOSE 8048
CMD ["python", "-m", "loop.runner"]
