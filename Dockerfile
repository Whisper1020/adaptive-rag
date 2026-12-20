ARG PYTHON_DEPS=dependencies
FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
WORKDIR /app
RUN useradd -m -u 10001 desk && mkdir /app/data && chown desk:desk /app/data
COPY pyproject.toml ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 && \
    python -c "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; print(*p['dependencies'], *p['optional-dependencies']['bge'], sep='\n')" > /tmp/requirements.txt && \
    pip install --no-cache-dir -r /tmp/requirements.txt

FROM ${PYTHON_DEPS}
USER root
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --force-reinstall --no-deps . && pip check
COPY knowledge ./knowledge
COPY knowledge_expanded ./knowledge_expanded
COPY --from=ui /ui/dist ./frontend/dist
USER desk
EXPOSE 8000
HEALTHCHECK --start-period=100s --interval=15s --timeout=6s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready',timeout=5)"]
CMD ["uvicorn","adaptive_rag.api.app:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log"]
