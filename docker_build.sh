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
# chmod +x docker_build.sh
# The Dockerfile path and image_name are optional:
#   ./docker_build.sh
#   ./docker_build.sh AgentName/Dockerfile
#   ./docker_build.sh AgentName/Dockerfile custom_image_name
#   ./docker_build.sh --clean
#   ./docker_build.sh --clean AgentName/Dockerfile custom_image_name

set -e

DEFAULT_DOCKERFILE_PATH="Dockerfile"
DEFAULT_IMAGE_NAME="benchmark_gpu"

CLEAN_BUILD=false
ARGS=()

for ARG in "$@"; do
    if [ "$ARG" = "--clean" ]; then
        CLEAN_BUILD=true
    else
        ARGS+=("$ARG")
    fi
done

DOCKERFILE_PATH=${ARGS[0]:-$DEFAULT_DOCKERFILE_PATH}
DOCKER_IMAGE_NAME=${ARGS[1]:-$DEFAULT_IMAGE_NAME}
DOCKER_CONTEXT_DIR=$(dirname "$DOCKERFILE_PATH")

DOCKER_BUILD_ARGS=()
if [ "$CLEAN_BUILD" = true ]; then
    DOCKER_BUILD_ARGS+=(--no-cache)
fi

echo "[*] Building Docker image: $DOCKER_IMAGE_NAME"
echo "[*] Using Dockerfile: $DOCKERFILE_PATH"
echo "[*] Clean build: $CLEAN_BUILD"

docker build "${DOCKER_BUILD_ARGS[@]}" -f "$DOCKERFILE_PATH" -t "$DOCKER_IMAGE_NAME" .

echo "Build complete. Image tag: $DOCKER_IMAGE_NAME"
