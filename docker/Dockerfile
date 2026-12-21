# Build from the repository root with scripts/local/build.sh.
ARG PROFILE=base
FROM python:3.11-slim-bookworm@sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY docker/core.txt /opt/requirements/core.txt
RUN pip install -r /opt/requirements/core.txt && mkdir -p /data /outputs /cache /opt/scenelm
# CUDA 12.8 libraries come with the pinned Linux PyTorch wheels.
FROM base AS gpu
COPY docker/gpu.txt /opt/requirements/
RUN pip install -r /opt/requirements/gpu.txt && pip check

FROM gpu AS farm
ENV FARM_ROOT=/farm
RUN mkdir -p /farm/src /farm/scripts
COPY docker/farm.txt /opt/requirements/
RUN pip install -r /opt/requirements/farm.txt && pip check

FROM gpu AS inference
COPY docker/inference.txt /opt/requirements/
RUN pip install -r /opt/requirements/inference.txt && pip check \
    && python -c "from transformers import Qwen3VLForConditionalGeneration"

FROM gpu AS geometry
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/geometry.txt /opt/requirements/
RUN pip install -r /opt/requirements/geometry.txt && pip check \
    && python -c "from depth_anything_3.api import DepthAnything3"

FROM geometry AS video
COPY docker/video.txt /opt/requirements/
RUN pip install -r /opt/requirements/video.txt && pip check \
    && python -c "from depth_anything_3.api import DepthAnything3; from transformers import Qwen3VLForConditionalGeneration"

FROM inference AS oval
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/oval.txt /opt/requirements/
RUN pip install -r /opt/requirements/oval.txt && pip check \
    && python -c "import dam; import kornia; from ultralytics import YOLOE"

# DeepSpeed probes nvcc at GPU startup, even with the standard PyTorch optimizer.
FROM base AS compiler
ADD --checksum=sha256:9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3 https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz /tmp/nvcc.tar.xz
ADD --checksum=sha256:8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68 https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz /tmp/runtime.tar.xz
ADD --checksum=sha256:0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b https://developer.download.nvidia.com/compute/cuda/redist/cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz /tmp/cccl.tar.xz
RUN mkdir /opt/cuda && for f in /tmp/*.tar.xz; do python -m tarfile -e "$f" /tmp/cuda; done \
    && cp -a /tmp/cuda/*/. /opt/cuda/ && ln -s lib /opt/cuda/lib64

FROM inference AS training
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY --from=compiler /opt/cuda /opt/cuda
ENV CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:${PATH}
RUN nvcc --version
COPY docker/training.txt /opt/requirements/
RUN pip install -r /opt/requirements/training.txt && pip check \
    && python -c "import deepspeed, peft, datasets"

# Keep source changes independent of the large model dependencies.
FROM ${PROFILE} AS runtime
WORKDIR /opt/scenelm
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY scenelm/*.py scenelm/viewer.html scenelm/
COPY scenelm/reference/v1/*.csv scenelm/reference/v1/*.json scenelm/reference/v1/
COPY oval/*.py oval/matterport3d.txt oval/prompts.json oval/
COPY evaluation/__init__.py evaluation/
COPY evaluation/farm/*.py evaluation/farm/*.json evaluation/farm/
COPY training/*.py training/
COPY training/configs/*.json training/configs/
COPY training/resources/ training/resources/
RUN pip install --no-deps . && scenelm-farm --help && scenelm-train recipe 2B > /dev/null && cd /tmp && python -m scenelm smoke && oval --help
WORKDIR /outputs
ENV HF_HOME=/cache/huggingface YOLO_CONFIG_DIR=/cache OVAL_WEIGHTS=/cache/oval/yoloe-26x-seg-pf.pt
CMD ["python", "-m", "scenelm", "smoke"]
