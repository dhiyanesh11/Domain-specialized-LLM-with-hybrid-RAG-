ARG PYTORCH_IMAGE=pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
FROM ${PYTORCH_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/huggingface

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY api ./api
COPY dashboard ./dashboard
COPY configs ./configs
RUN python -m pip install --upgrade pip && python -m pip install -e ".[all]"

EXPOSE 8000 8501
CMD ["uvicorn", "api.runtime:app", "--host", "0.0.0.0", "--port", "8000"]
