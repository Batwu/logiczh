# Build the two targets with pinned, clean dci and pi named contexts.
FROM ghcr.io/astral-sh/uv:0.9.11 AS uv
FROM node:22-bookworm-slim AS runtime
ARG DCI_REVISION
ARG PI_REVISION
LABEL org.zhquest.dci.revision=$DCI_REVISION org.zhquest.pi.revision=$PI_REVISION
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3 python-is-python3 ripgrep \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 10001 -g 10001 /corpus /bridge /work \
    && rmdir /var/tmp && ln -s /tmp /var/tmp
WORKDIR /opt/dci
ENV HOME=/tmp TMPDIR=/tmp
COPY bridge.mjs ./

FROM runtime AS build
WORKDIR /build
COPY --from=pi package.json package-lock.json tsconfig*.json ./
COPY --from=pi packages/ packages/
# Keep the catalog from the checkout. The upstream AI build regenerates it online.
RUN HUSKY=0 npm ci && npm run build --workspace packages/tui \
    && (cd packages/ai && ../../node_modules/.bin/tsgo -p tsconfig.build.json) \
    && npm run build --workspace packages/agent && npm run build --workspace packages/coding-agent

FROM runtime AS pi-runtime
LABEL org.zhquest.dci.tools="read,grep"
COPY --from=build /build/node_modules pi-mono/node_modules
COPY --from=build /build/packages/tui/package.json pi-mono/packages/tui/
COPY --from=build /build/packages/tui/dist pi-mono/packages/tui/dist
COPY --from=build /build/packages/tui/node_modules pi-mono/packages/tui/node_modules
COPY --from=build /build/packages/ai/package.json pi-mono/packages/ai/
COPY --from=build /build/packages/ai/dist pi-mono/packages/ai/dist
COPY --from=build /build/packages/ai/node_modules pi-mono/packages/ai/node_modules
COPY --from=build /build/packages/agent/package.json pi-mono/packages/agent/
COPY --from=build /build/packages/agent/dist pi-mono/packages/agent/dist
COPY --from=build /build/packages/agent/node_modules pi-mono/packages/agent/node_modules
COPY --from=build /build/packages/coding-agent/package.json pi-mono/packages/coding-agent/
COPY --from=build /build/packages/coding-agent/dist pi-mono/packages/coding-agent/dist
COPY --from=build /build/packages/coding-agent/node_modules pi-mono/packages/coding-agent/node_modules

FROM pi-runtime AS tools
LABEL org.zhquest.dci.role="tools"
COPY worker.mjs install_bridge.mjs ./
RUN node install_bridge.mjs tools
ENV PI_OFFLINE=1
USER 10001:10001
WORKDIR /corpus
CMD ["node", "/opt/dci/worker.mjs"]

FROM pi-runtime AS controller
LABEL org.zhquest.dci.role="controller"
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=dci pyproject.toml uv.lock README.md LICENSE ./
COPY --from=dci src/ src/
COPY --from=dci scripts/bcplus_eval/run_bcplus_eval.py scripts/bcplus_eval/
COPY install_bridge.mjs verify.mjs prompt.py ./
RUN node install_bridge.mjs && uv sync --locked --no-dev --python /usr/bin/python3
ENV UV_NO_SYNC=1 UV_OFFLINE=1 UV_CACHE_DIR=/tmp/uv MPLCONFIGDIR=/tmp/matplotlib PYTHONDONTWRITEBYTECODE=1
