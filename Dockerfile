# CPU image for the API. Build:  docker build -t jd-extractor .
# Run:  docker run -p 8000:8000 -v /path/to/adapter:/adapter -e JDX_ADAPTER_PATH=/adapter jd-extractor
# The adapter is not baked in. Mount a folder or set JDX_ADAPTER_PATH to a Hub repo id.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /srv

RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install transformers==5.3.0 peft==0.19.1 accelerate==1.13.0 numpy==2.4.6 \
    fastapi==0.136.1 uvicorn==0.46.0 pydantic==2.13.4

COPY jdx ./jdx
COPY api ./api

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
