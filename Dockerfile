FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home app

COPY requirements.txt /app/requirements.txt

RUN python -m pip install -r /app/requirements.txt \
    && python -m pip check

COPY src/ /app/src/
COPY docs/ /app/docs/

RUN mkdir -p /app/data \
    && chown 10001:10001 /app/data

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD ["python", "-c", "import json\nimport urllib.request\n\nclass RejectRedirect(urllib.request.HTTPRedirectHandler):\n    def redirect_request(self, req, fp, code, msg, headers, newurl):\n        return None\n\nopener = urllib.request.build_opener(\n    urllib.request.ProxyHandler({}),\n    RejectRedirect(),\n)\n\ntry:\n    with opener.open(\n        \"http://127.0.0.1:8000/health/live\",\n        timeout=2,\n    ) as response:\n        payload = response.read(1025)\n        healthy = (\n            response.status == 200\n            and len(payload) <= 1024\n            and json.loads(payload) == {\n                \"status\": \"alive\",\n                \"service\": \"ai-incident-copilot\",\n            }\n        )\nexcept Exception:\n    healthy = False\n\nraise SystemExit(0 if healthy else 1)"]

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
