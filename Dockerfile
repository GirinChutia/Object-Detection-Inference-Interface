# ODII images. See docs/docker.md.
#
#   docker build --target serve -t odii:serve .    # ONNX bundles and .onnx files, no PyTorch
#   docker build -t odii:full .                    # Studio, export and every other command
#   docker build --build-arg ACCEL=cu130 ...       # NVIDIA GPU (CUDA 13.0), either target

# the version of the parity baselines
ARG TORCH_VERSION=2.14.1
# cpu or cu130
ARG ACCEL=cpu

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Any user can write the cache and the working directory, so `--user` works too.
RUN useradd --create-home --uid 1000 odii \
    && mkdir -p /models /work /home/odii/.cache \
    && chmod 755 /home/odii \
    && chown odii:odii /work /home/odii/.cache \
    && chmod 1777 /work /home/odii/.cache
COPY pyproject.toml docker/requirements.py /opt/odii-build/
# Lets the loader find the CUDA libraries that pip installs. Does nothing without them.
RUN printf '%s\n' \
      '#!/bin/sh' \
      'find /usr/local/lib/python3.12/site-packages/nvidia -type d -name lib \' \
      '  > /etc/ld.so.conf.d/odii-nvidia.conf 2>/dev/null || true' \
      'ldconfig' > /usr/local/bin/link-nvidia-libs \
    && chmod +x /usr/local/bin/link-nvidia-libs
ENV HOME=/home/odii \
    ODII_HOST=0.0.0.0
WORKDIR /work
# both servers stop cleanly on an interrupt; as the first process they would ignore SIGTERM
STOPSIGNAL SIGINT
ENTRYPOINT ["odii"]


FROM base AS serve
ARG ACCEL
RUN python /opt/odii-build/requirements.py /opt/odii-build/pyproject.toml \
      --accel "$ACCEL" --extra onnx > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && link-nvidia-libs
RUN --mount=type=bind,target=/tmp/src,rw pip install --no-deps /tmp/src
RUN python -c "import importlib.util, sys, odii.runtime.serve; assert importlib.util.find_spec('torch') is None, 'torch must not be installed'"
ARG BUILD_ID=
ENV ODII_BUILD=$BUILD_ID
USER odii
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"]
CMD ["serve", "/models/bundle"]


# last, so it is what `docker build .` makes
FROM base AS full
ARG ACCEL
ARG TORCH_VERSION
# pip picks the torchvision built for this torch
RUN pip install "torch==$TORCH_VERSION" torchvision \
      --index-url "https://download.pytorch.org/whl/$ACCEL"
RUN python /opt/odii-build/requirements.py /opt/odii-build/pyproject.toml \
      --accel "$ACCEL" --extra torch --extra detr --extra export --extra eval \
      > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && link-nvidia-libs
RUN --mount=type=bind,target=/tmp/src,rw pip install --no-deps /tmp/src
ARG BUILD_ID=
# Studio binds 0.0.0.0 here, so it is told which host names are its own
ENV ODII_BUILD=$BUILD_ID \
    ODII_ALLOWED_HOSTS=localhost
USER odii
EXPOSE 7860 8080
CMD ["ui", "--no-open"]
