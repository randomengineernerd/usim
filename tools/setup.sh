#!/usr/bin/env bash
# usim setup - one command from a fresh clone to a running viewer.
#
#   ./scripts/setup.sh              install, export the demo, print how to open it
#   ./scripts/setup.sh --serve      also start a local web server on port 8000
#   ./scripts/setup.sh --no-venv    use system python packages instead
#
# Idempotent: safe to run again after pulling changes.

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
SERVE=0
USE_VENV=1

for arg in "$@"; do
  case "$arg" in
    --serve)   SERVE=1 ;;
    --no-venv) USE_VENV=0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
warn() { printf '\033[33m%s\033[0m\n' "$*" >&2; }
die() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

say "1/4  checking python"
command -v python3 >/dev/null || die "python3 is not installed"
PYVER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "    python $PYVER"

PY=python3

if [ "$USE_VENV" = 1 ]; then
  say "2/4  virtual environment"
  if [ ! -x ".venv/bin/python" ]; then
    rm -rf .venv
    # venv fails with a confusing message when python3-venv is missing, so
    # catch it here and say exactly what to install.
    if ! python3 -m venv .venv 2>/tmp/usim_venv_err; then
      warn "python3 -m venv failed:"
      sed 's/^/    /' /tmp/usim_venv_err >&2
      cat >&2 <<EOF

  Install the venv package and run this script again:

      sudo apt install python3-venv python3-full

  Or skip the venv entirely and use the system packages:

      sudo apt install python3-numpy python3-h5py
      ./scripts/setup.sh --no-venv
EOF
      exit 1
    fi
  fi
  PY="$ROOT/.venv/bin/python"
  [ -x "$PY" ] || die "the virtual environment exists but $PY is missing; rm -rf .venv and retry"
  echo "    $("$PY" --version)"

  say "3/4  installing python packages"
  # PIP_USER=1 makes pip refuse to install inside a venv ("user site-packages
  # are not visible in this virtualenv"), so clear it for these calls.
  export PIP_USER=0
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  "$PY" -m pip install --quiet --upgrade pip
  if ! "$PY" -m pip install --quiet -r requirements.txt; then
    die "installing requirements failed. Try:  $PY -m pip install -r requirements.txt  and read the error above."
  fi
  # rebound is optional: only the cross-check needs it, and it may not build
  # on the newest Python. Do not fail the setup if it does not install.
  "$PY" -m pip install --quiet rebound 2>/dev/null \
    && echo "    rebound installed (cross-check available)" \
    || echo "    rebound not installed (optional; python/tests/test_rebound.py will skip)"
else
  say "2/4  system python, no venv"
  python3 -c 'import numpy' 2>/dev/null \
    || die "numpy is missing. Install it with:  sudo apt install python3-numpy"
  python3 -c 'import h5py' 2>/dev/null \
    || warn "h5py is missing; HDF5 snapshots will not work (sudo apt install python3-h5py)"
  say "3/4  skipping package install"
fi

say "4/4  exporting the demo scene"
"$PY" python/usim/export_viewer.py \
  --scene configs/solar_system_demo.json --frames 200 --out engine/data/scene.js

cat <<EOF

Done.

  Open the viewer:  engine/index.html
  In WSL, either open it from Windows:

      explorer.exe "\$(wslpath -w engine/index.html)"

  or serve it and use a normal browser tab:

      $PY -m http.server 8000 --directory engine
      # then open http://localhost:8000

  Tests:

      $PY python/tests/test_physics.py
      $PY python/tests/test_entities.py
      $PY python/tests/test_rebound.py
EOF

if [ "$SERVE" = 1 ]; then
  say "serving engine/ on http://localhost:8000  (ctrl-c to stop)"
  exec "$PY" -m http.server 8000 --directory engine
fi
