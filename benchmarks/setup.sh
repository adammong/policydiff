#!/usr/bin/env bash
# Prepare a Python 3.12 environment for benchmark sweeps. Runs no inference.
#
#   benchmarks/setup.sh             # create .venv-bench and install policydiff[vla]
#   benchmarks/setup.sh --download  # also prefetch the checkpoints in benchmarks/libero.json
#   benchmarks/setup.sh --check     # report what is installed, change nothing
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv-bench}"
PY="$VENV/bin/python"
DOWNLOAD=0
CHECK=0
for arg in "$@"; do
  case "$arg" in
    --download) DOWNLOAD=1 ;;
    --check) CHECK=1 ;;
    *) echo "Unknown option $arg" >&2; exit 2 ;;
  esac
done

check() {
  if [ ! -x "$PY" ]; then echo "No environment at $VENV. Run benchmarks/setup.sh"; return 1; fi
  "$PY" - <<'EOF'
import importlib.util, platform, sys
print(f"Python {platform.python_version()} at {sys.executable}")
for mod in ("policydiff", "lerobot", "libero", "torch", "mujoco"):
    print(f"  {mod:10} {'ok' if importlib.util.find_spec(mod) else 'MISSING'}")
try:
    import torch
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"  device     {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
except Exception as exc:
    print(f"  device     unknown ({exc})")
EOF
}

if [ "$CHECK" = 1 ]; then check; exit $?; fi

if ! command -v uv >/dev/null; then
  echo "Install uv first: https://docs.astral.sh/uv/ (or create a Python 3.12 venv at $VENV yourself)" >&2
  exit 1
fi

[ -x "$PY" ] || uv venv --python 3.12 "$VENV"
uv pip install --python "$PY" -e "$ROOT[vla]"
if [ "$(uname -s)" = Darwin ]; then
  # LeRobot installs LIBERO only on Linux.
  uv pip install --python "$PY" hf-libero
fi

if [ "$DOWNLOAD" = 1 ]; then
  "$PY" - "$ROOT/benchmarks/libero.json" <<'EOF'
import json, sys
from huggingface_hub import snapshot_download
config = json.load(open(sys.argv[1]))
for repo in (config["policy_a"], config["policy_b"]):
    print(f"Downloading {repo}")
    print("  ->", snapshot_download(repo))
EOF
fi

check
cat <<EOF

Environment ready. Activate it with: source "$VENV/bin/activate"
Then plan the sweep:  python benchmarks/sweep.py benchmarks/libero-smoke.json --dry-run
EOF
