FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS secure-base

# Targeted OS security updates with minimum version checks.
RUN set -eu; \
    apt-get update; \
    apt-get install -y --no-install-recommends --only-upgrade libc-bin libc6 libssl3t64 login.defs openssl openssl-provider-legacy passwd; \
    installed="$(dpkg-query -W -f='${Version}' libc-bin)"; \
    dpkg --compare-versions "$installed" ge '2.41-12+deb13u6'; \
    installed="$(dpkg-query -W -f='${Version}' libc6)"; \
    dpkg --compare-versions "$installed" ge '2.41-12+deb13u6'; \
    installed="$(dpkg-query -W -f='${Version}' libssl3t64)"; \
    dpkg --compare-versions "$installed" ge '3.5.10-1~deb13u1'; \
    installed="$(dpkg-query -W -f='${Version}' login.defs)"; \
    dpkg --compare-versions "$installed" ge '1:4.17.5-0+deb13u1'; \
    installed="$(dpkg-query -W -f='${Version}' openssl)"; \
    dpkg --compare-versions "$installed" ge '3.5.10-1~deb13u1'; \
    installed="$(dpkg-query -W -f='${Version}' openssl-provider-legacy)"; \
    dpkg --compare-versions "$installed" ge '3.5.10-1~deb13u1'; \
    installed="$(dpkg-query -W -f='${Version}' passwd)"; \
    dpkg --compare-versions "$installed" ge '1:4.17.5-0+deb13u1'; \
    rm -rf /var/lib/apt/lists/*

FROM secure-base AS builder

WORKDIR /build

COPY requirements.lock.txt /build/requirements.lock.txt

RUN python -m venv --without-pip /opt/venv \
    && python -m pip --python /opt/venv/bin/python install \
        --no-cache-dir \
        --index-url https://pypi.org/simple \
        --require-hashes \
        --only-binary=:all: \
        -r /build/requirements.lock.txt \
    && python -m pip --python /opt/venv/bin/python check

FROM secure-base AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid 10001 --create-home app

COPY requirements.txt /app/requirements.txt

COPY requirements.lock.txt /app/requirements.lock.txt

RUN python -m pip uninstall -y pip

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:${PATH}"

COPY src/ /app/src/
COPY docs/ /app/docs/

RUN mkdir -p /app/data \
    && chown 10001:10001 /app/data

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD ["python", "-c", "import json\nimport urllib.request\n\nclass RejectRedirect(urllib.request.HTTPRedirectHandler):\n    def redirect_request(self, req, fp, code, msg, headers, newurl):\n        return None\n\nopener = urllib.request.build_opener(\n    urllib.request.ProxyHandler({}),\n    RejectRedirect(),\n)\n\ntry:\n    with opener.open(\n        \"http://127.0.0.1:8000/health/live\",\n        timeout=2,\n    ) as response:\n        payload = response.read(1025)\n        healthy = (\n            response.status == 200\n            and len(payload) <= 1024\n            and json.loads(payload) == {\n                \"status\": \"alive\",\n                \"service\": \"ai-incident-copilot\",\n            }\n        )\nexcept Exception:\n    healthy = False\n\nraise SystemExit(0 if healthy else 1)"]

CMD ["python", "-m", "uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
