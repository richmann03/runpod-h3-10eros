FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    SHELL=/bin/bash \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential \
        git wget curl ca-certificates ffmpeg libgl1 libglib2.0-0 \
        openssh-server tini \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd

RUN python3 -m venv /opt/venv \
    && pip install --upgrade pip wheel setuptools \
    && pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 \
    && pip freeze | grep -iE "^(torch|torchvision|torchaudio)==" > /opt/torch-constraints.txt

ARG COMFYUI_REF=master
RUN git clone --depth 1 --branch ${COMFYUI_REF} https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI \
    && pip install -r /opt/ComfyUI/requirements.txt -c /opt/torch-constraints.txt \
    && git clone --depth 1 https://github.com/Comfy-Org/ComfyUI-Manager.git /opt/ComfyUI/custom_nodes/ComfyUI-Manager \
    && pip install -r /opt/ComfyUI/custom_nodes/ComfyUI-Manager/requirements.txt -c /opt/torch-constraints.txt

RUN pip install -c /opt/torch-constraints.txt \
        "huggingface_hub[hf_xet,hf_transfer]" \
        fastapi \
        "uvicorn[standard]" \
        httpx \
        websockets \
        python-multipart \
        pillow \
        imageio-ffmpeg \
        jupyterlab

COPY scripts/start.sh /opt/app/scripts/start.sh
COPY scripts/download_models.py /opt/app/scripts/download_models.py
COPY app/ /opt/app/app/

RUN chmod +x /opt/app/scripts/start.sh

WORKDIR /opt/ComfyUI

EXPOSE 8080/tcp 8188/tcp 8888/tcp 22/tcp

ENTRYPOINT ["/usr/bin/tini", "-s", "--"]
CMD ["/opt/app/scripts/start.sh"]
