# Build with the pinned DCI checkout as the main context and Pi as the pi context.
FROM ghcr.io/astral-sh/uv:0.9.11 AS uv
FROM node:22-bookworm-slim
ARG DCI_REVISION
ARG PI_REVISION
LABEL org.zhquest.dci.revision=$DCI_REVISION org.zhquest.pi.revision=$PI_REVISION
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 ripgrep \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /opt/dci
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
COPY scripts/bcplus_eval/run_bcplus_eval.py scripts/bcplus_eval/
COPY --from=pi . /opt/dci/pi-mono
RUN uv sync --locked --no-dev --python /usr/bin/python3
RUN cd pi-mono && HUSKY=0 npm ci && npm run build
ENV UV_NO_SYNC=1 UV_OFFLINE=1 HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib
