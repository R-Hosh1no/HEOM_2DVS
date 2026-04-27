#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=""

python -m venv /tmp/venv
source /tmp/venv/bin/activate

echo "===== PYTHON INFO ====="
python --version
pip --version
which python
which pip
echo "======================="

pip install -U pip

WHEEL=$(ls /workspace/wheelhouse/cpu/*.whl | head -n 1)

echo "===== TRY INSTALL WHEEL (EXPECTED FAILURE) ====="

if pip install "$WHEEL"; then
    echo "ERROR: wheel installed on musl system!"
    exit 1
else
    echo "OK: wheel correctly rejected on Alpine (musl)"
fi