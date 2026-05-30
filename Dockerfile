FROM python:3.10-slim

LABEL maintainer="Laila Hamza <laila.h003@ucd.ac.ma>"
LABEL description="Replication environment — AI-Augmented DevSecOps Pipeline (IEEE 2025)"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    git \
    ca-certificates \
    tar \
    gzip \
    && rm -rf /var/lib/apt/lists/*

# ── Security scanning tools ────────────────────────────────────────────────────

# Semgrep v1.163.0
RUN pip install --no-cache-dir semgrep==1.163.0

# Grype v0.112.0
RUN curl -sSfL https://raw.githubusercontent.com/anchore/grype/main/install.sh \
    | sh -s -- -b /usr/local/bin v0.112.0

# Gitleaks v8.30.1
RUN wget -q https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz \
    && tar -xzf gitleaks_8.30.1_linux_x64.tar.gz -C /usr/local/bin gitleaks \
    && rm gitleaks_8.30.1_linux_x64.tar.gz

# ── Python ML dependencies ─────────────────────────────────────────────────────
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# ── Working directory & data ───────────────────────────────────────────────────
WORKDIR /workspace

COPY alerts_labeled.csv        ./alerts_labeled.csv
COPY alerts_enriched.csv       ./alerts_enriched.csv
COPY pipeline_ml.py            ./pipeline_ml.py
COPY run_analyses.py           ./run_analyses.py
COPY results.json              ./results.json
COPY ablation_results.json     ./ablation_results.json

# Patch default paths in pipeline_ml.py to use /workspace
RUN sed -i 's|/Users/laila/Documents/DOCS/cahier-de-charge-devsecops/research/normalized/|/workspace/|g' pipeline_ml.py \
 && sed -i 's|/Users/laila/Documents/DOCS/cahier-de-charge-devsecops/|/workspace/|g' pipeline_ml.py

# ── Verify tool versions ───────────────────────────────────────────────────────
RUN echo "=== Tool versions ===" \
 && semgrep --version \
 && grype version \
 && gitleaks version \
 && python -c "import xgboost; print('xgboost', xgboost.__version__)" \
 && python -c "import sklearn; print('scikit-learn', sklearn.__version__)"

# Default: run full ML pipeline
CMD ["python", "pipeline_ml.py"]
