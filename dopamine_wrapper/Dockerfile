# -----------------------------------------------------------------------------
# NVIDIA JAX-Compatible Base Image
# -----------------------------------------------------------------------------
FROM nvcr.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

WORKDIR /workspaces/
ENV PYTHONPATH=""
ENV FLAX_RETURN_FROZENDICT=1

# -----------------------------------------------------------------------------
# System Dependencies
# -----------------------------------------------------------------------------
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends --assume-yes \
    tzdata git wget libgl1-mesa-glx libsnappy-dev \
    build-essential cmake curl make gdb unrar \
    python3 python3-pip python3-dev && \
    ln -s /usr/bin/python3 /usr/bin/python && \
    python3 -m pip install --upgrade pip setuptools wheel

# -----------------------------------------------------------------------------
# Install Dopamine from source
# -----------------------------------------------------------------------------
RUN git clone https://github.com/google/dopamine.git && \
    cd dopamine && \
    git checkout bec5f4e108b0572e58fc1af73136e978237c8463

# -----------------------------------------------------------------------------
# Install explicitly pinned dependencies
# -----------------------------------------------------------------------------
COPY dopamine_wrapper/requirements.txt /workspaces/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# TFP requires the tf_keras namespace, but installing tf-keras normally pulls
# the GPU-enabled tensorflow distribution. Use tensorflow-cpu instead.
RUN pip install --no-cache-dir --no-deps tf-keras==2.18.0

# -----------------------------------------------------------------------------
# OpenAI Baselines (minimal required subset)
# -----------------------------------------------------------------------------
RUN mkdir -p /workspaces/openai && \
    git clone https://github.com/openai/baselines.git /tmp/baselines && \
    cd /tmp/baselines && \
    git checkout 2bca790 && \
    mkdir -p /workspaces/openai/baselines && \
    cp -r baselines/common /workspaces/openai/baselines/ && \
    cp LICENSE /workspaces/openai/baselines/LICENSE && \
    touch /workspaces/openai/baselines/__init__.py && \
    rm -rf /tmp/baselines

# -----------------------------------------------------------------------------
# Python path
# -----------------------------------------------------------------------------
ENV PYTHONPATH="/workspaces/dopamine:/workspaces/openai:${PYTHONPATH}"
