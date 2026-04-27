#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=""

# ------------------------------
# cleanup handler
# ------------------------------
cleanup() {
  if [ -d "/tmp/venv" ]; then
    echo "== Cleaning up venv =="
    rm -rf /tmp/venv
  fi
}
trap cleanup EXIT

# ------------------------------
# fresh venv (container-only)
# ------------------------------
python -m venv /tmp/venv
source /tmp/venv/bin/activate

echo "===== PYTHON INFO ====="
python --version
pip --version
echo "======================="

python -m pip install -U pip
pip install pytest

# ------------------------------
# install wheel
# ------------------------------
WHEEL=$(ls /workspace/wheelhouse/cpu/*.whl | head -n 1)
pip install "$WHEEL"

# ------------------------------
# isolate test execution
# ------------------------------
TMPDIR=$(mktemp -d)
cp -r /workspace/tests "$TMPDIR/"
cd "$TMPDIR"

pytest -q --import-mode=importlib tests