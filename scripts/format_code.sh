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

# chmod +x scripts/format_code.sh
set -e

# Always run from the benchmark/project root.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ensure existence of python3
if ! command -v python3 &>/dev/null; then
    echo "python3 not found"
    exit 1
fi

# ensure ~/.local/bin is in PATH
#export PATH="$HOME/.local/bin:$PATH"

REQUIRED_TOOLS=("pre-commit" "black" "isort" "ruff" "pyupgrade")

# check for missing tools
missing=()
for tool in "${REQUIRED_TOOLS[@]}"; do
    if ! command -v "$tool" &>/dev/null; then
        missing+=("$tool")
    fi
done

if [ ${#missing[@]} -gt 0 ]; then
    echo "Missing development tools: ${missing[*]}"
    echo "Install them with:"
    echo "  python -m pip install -r requirements-dev.txt"
    exit 1
fi

echo "Running formatter pipeline..."
# run pre-commit against files in this directory tree only
find . \
  \( -name .git \
     -o -name .venv \
     -o -name build \
     -o -name dist \
     -o -name atari_results \
     -o -name __pycache__ \
  \) -prune \
  -o -type f -print0 \
| xargs -0 -r pre-commit run --files

echo "Formatting complete."
