FROM nvcr.io/nvidia/pytorch:26.04-py3

WORKDIR /workspaces/
COPY requirements.txt /workspaces/requirements.txt

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends --assume-yes \
    python3 python3-pip python3-dev \
    tmux ffmpeg

RUN python -m pip install --upgrade pip
RUN pip install -r requirements.txt
