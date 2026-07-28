# Reproducible environment for OvaRisk-ML (Python 3.8.5)
# Build:  docker build -t ovarisk-ml .
# Run:    docker run -it --rm -p 8888:8888 -v "$PWD":/work ovarisk-ml
#         then open Jupyter at the printed URL.

FROM python:3.8.5-slim

LABEL project="OvaRisk-ML" \
      description="Ovarian cancer risk prediction (clinico-genetic ML) — reproducible environment"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System runtime/build dependencies (libgomp1 is needed at runtime by xgboost/catboost).
# python:3.8.5-slim is Debian "buster", now moved to archive.debian.org, so repoint apt
# to the archive and skip the expired Valid-Until check before installing.
RUN sed -i -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|g' \
           -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|g' \
           -e '/buster-updates/d' /etc/apt/sources.list && \
    apt-get -o Acquire::Check-Valid-Until=false update && \
    apt-get install -y --no-install-recommends build-essential libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /work

# Install pinned Python dependencies.
# cupy (GPU-only) is dropped for this CPU container — the models were trained on CPU
# (task_type=CPU); requirements.txt keeps the full/faithful environment record.
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade "pip==24.2" && \
    grep -viE '^(cupy|fastrlock)' /tmp/requirements.txt > /tmp/requirements-cpu.txt && \
    pip install -r /tmp/requirements-cpu.txt && \
    pip install jupyterlab

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]
