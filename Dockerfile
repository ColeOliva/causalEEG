# Stage 1: Build React/TypeScript/Canvas UI
FROM node:20-slim AS web-builder
WORKDIR /web
COPY web/package.json ./
RUN npm install
COPY web/ ./
RUN npm run build

# Stage 2: FastAPI WebSocket streaming server
FROM python:3.11-slim
WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY artifacts/ ./artifacts/
COPY benchmarks/ ./benchmarks/
COPY --from=web-builder /web/dist ./web/dist

RUN pip install --no-cache-dir -e ".[api]" && \
    pip install --no-cache-dir "onnxruntime>=1.18"

EXPOSE 8000
CMD ["python", "-m", "causal_eeg.server"]
