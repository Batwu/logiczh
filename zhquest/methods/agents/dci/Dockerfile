FROM node:22-bookworm-slim AS build
WORKDIR /opt/dci
COPY pi/package*.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY pi/tsconfig.json ./
COPY pi/src/ src/
RUN npm run build && npm prune --omit=dev --ignore-scripts --no-audit --no-fund

FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates ripgrep \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/dci
COPY --from=build /opt/dci/package.json ./
COPY --from=build /opt/dci/node_modules node_modules/
COPY --from=build /opt/dci/dist dist/
ENV PI_OFFLINE=1 HOME=/tmp
USER node
WORKDIR /corpus
CMD ["sleep", "infinity"]
