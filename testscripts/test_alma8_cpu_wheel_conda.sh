#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH=""

source /opt/conda/etc/profile.d/conda.sh

echo "===== CREATE CONDA ENV ====="

conda create -y -n heomtest python=3.12
conda activate heomtest

echo "===== INSTALL BASE TOOLS ====="

pip install -U pip pytest

echo "===== INSTALL WHEEL ====="

WHEEL=$(ls /workspace/wheelhouse/cpu/*.whl | head -n 1)

pip install "$WHEEL"

echo "===== COPY TESTS ====="

TMPDIR=$(mktemp -d)
cp -r /workspace/tests "$TMPDIR"

cd "$TMPDIR"

echo "===== PYTEST START ====="

pytest -vv tests