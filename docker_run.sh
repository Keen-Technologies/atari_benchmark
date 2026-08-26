#!/bin/bash
# Copyright 2026 Keen Technologies, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# To run:
# chmod +x docker_run.sh
#
# The image_name is optional, if not provided will default.
#./run_docker.sh
#./run_docker.sh custom_image_name

set -e

DEFAULT_IMAGE_NAME="benchmark_gpu"
DOCKER_IMAGE_NAME=${1:-$DEFAULT_IMAGE_NAME}

# Assume current directory is the code folder
# Inside the container, /path/to/code will be mounted as /workspaces/code
CODE_FOLDER_PATH="$(pwd)"

FOLDER_NAME="$(basename "$CODE_FOLDER_PATH")"
MOUNT_POINT="/workspaces/$FOLDER_NAME"

echo "[*] Running Docker container from image: $DOCKER_IMAGE_NAME"
echo "[*] Mounting host path: $CODE_FOLDER_PATH into container path: $MOUNT_POINT"

docker run --rm -it \
    -v "$CODE_FOLDER_PATH:$MOUNT_POINT" \
    -w "$MOUNT_POINT" \
    ${CUDA_VISIBLE_DEVICES:+-e CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"} \
    --gpus=all \
    --ipc=host \
    --ulimit=memlock=-1 \
    --ulimit=stack=67108864 \
    "$DOCKER_IMAGE_NAME"
