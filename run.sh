#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export GENIE_PROJECT_ROOT="$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ "$MUJOCO_GL" == egl ]]; then
    export EGL_PLATFORM="${EGL_PLATFORM:-surfaceless}"
    mesa_egl=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    if [[ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" && -f "$mesa_egl" ]]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES="$mesa_egl"
    fi
fi
if [[ "${1:-}" == cell-cycle ]]; then
    shift
    # Keep the capture's native solver separate from the 3.3.7 lab tasks.
    export PYTHONPATH="$PWD:$PWD/vendor/platform"
    exec "${CELL_CYCLE_PYTHON:-$PWD/cell-env/bin/python}" -B -m cell_cycle "$@"
fi
export PYTHONPATH="$PWD:$PWD/vendor/platform:$PWD/vendor/antigravity:$PWD/python-deps:$PWD/vendor/deepmind"
if [[ "${1:-}" == platform ]]; then
    shift
    exec "$PWD/reader-env/bin/python" -B platform_entry.py "$@"
fi
if [[ "${1:-}" == publish ]]; then
    shift
    exec "$PWD/reader-env/bin/python" -B publish_raw.py "$@"
fi
if [[ "${1:-}" == check-platform ]]; then
    exec "$PWD/reader-env/bin/python" -B check_platform.py
fi
if [[ "${1:-}" == shared-bench ]]; then
    shift
    exec "$PWD/reader-env/bin/python" -B shared_bench.py "$@"
fi
if [[ "${1:-}" == render-cleaner-preview ]]; then
    shift
    exec "$PWD/reader-env/bin/python" -B offline-showcase/render_cleaner.py "$@"
fi
exec "$PWD/reader-env/bin/python" -B collection.py "$@"
