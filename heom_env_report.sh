#!/bin/sh

echo "===== HEOM Environment Report ====="
echo

echo "== Date =="
date
echo

echo "== OS =="
uname -a
[ -f /etc/os-release ] && cat /etc/os-release
echo

echo "== glibc =="
ldd --version 2>/dev/null | head -n1
echo

echo "== Python =="
python3 --version 2>/dev/null
which python3 2>/dev/null
echo

echo "== pip =="
python3 -m pip --version 2>/dev/null
echo

echo "== Python packages (important) =="

python3 - <<'EOF'
import importlib

pkgs = [
"numpy",
"scipy",
"matplotlib",
"h5py"
]

for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(p, m.__version__)
    except:
        print(p, "not installed")
EOF

echo
echo "== HEOM package =="

python3 - <<'EOF'
try:
    import HEOM_2DVS
    print("HEOM_2DVS version:", getattr(HEOM_2DVS,"__version__","unknown(But currently, ver number is not defined. Don't worry.)"))
except Exception as e:
    print("HEOM_2DVS import failed:", e)
EOF

echo
echo "== CPU =="
lscpu 2>/dev/null || cat /proc/cpuinfo | head
echo

echo "== Memory =="
free -h 2>/dev/null
echo

echo "== GPU =="
nvidia-smi 2>/dev/null || echo "nvidia-smi not found"
echo

echo "== CUDA toolkit =="
nvcc --version 2>/dev/null || echo "nvcc not found"
echo

echo "== pip freeze =="
python3 -m pip freeze 2>/dev/null
echo

echo "===== END ====="

#command : sh heom_env_report.sh > heom_env.txt