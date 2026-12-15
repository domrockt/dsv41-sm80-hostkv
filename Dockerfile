# syntax=docker/dockerfile:1
# DeepSeek-V4.1-Flash on 4x SM80 (80 GB) with a host-RAM KV pool and RAM/NVMe KV tiers.
# The base image is pinned by digest. All patches are exact-text edits of that image, checked before and after.
ARG BASE_IMAGE=ghcr.io/canoziia/vllm-sm80@sha256:048c1bfe5d8264a5c85e94e5b5699dff498290ca4803154804c2a58cfc65e714
FROM ${BASE_IMAGE}

ARG SITE_PACKAGES=/usr/local/lib/python3.14/dist-packages
ARG ROOT=/opt/dsv41-sm80-hostkv

COPY LICENSE NOTICE ${ROOT}/
COPY patches ${ROOT}/patches
COPY nvmekv ${ROOT}/nvmekv

# 1. vLLM patches (base check, edits, row-store library, check against the expected result)
RUN bash ${ROOT}/patches/apply.sh ${SITE_PACKAGES}

# 2. nvmekv: the verified NVMe tier. Installed from source without touching the base image's dependencies.
RUN set -eux; \
    cp -r ${ROOT}/nvmekv /tmp/nvmekv-build; \
    cd /tmp/nvmekv-build; \
    python3 -m pip install --no-deps --no-build-isolation --no-index --no-cache-dir --disable-pip-version-check .; \
    cd /; rm -rf /tmp/nvmekv-build

# 3. CPU self-tests. The build fails if one of them fails.
RUN bash ${ROOT}/patches/selftest.sh ${SITE_PACKAGES}

ARG VERSION=dev
ARG SOURCE_URL=""
LABEL org.opencontainers.image.title="dsv41-sm80-hostkv" \
      org.opencontainers.image.description="DeepSeek-V4.1-Flash on SM80 GPUs with a host-RAM KV pool and RAM/NVMe KV tiers, based on canoziia/vllm-sm80" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.source="${SOURCE_URL}" \
      io.dsv41-sm80-hostkv.base="ghcr.io/canoziia/vllm-sm80@sha256:048c1bfe5d8264a5c85e94e5b5699dff498290ca4803154804c2a58cfc65e714"
