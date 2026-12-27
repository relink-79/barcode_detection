#!/usr/bin/env bash
set -eu
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
venv="/home/jetson/바탕화면/barcode-reader/.venv"
export PYTHONPATH="$app_dir/extra:$app_dir/packages:$app_dir/runtime/usr/lib/python3.12/dist-packages:$app_dir/runtime/usr/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$app_dir/runtime/usr/lib/aarch64-linux-gnu:$venv/lib/python3.12/site-packages/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export YOLO_AUTOINSTALL=false
if (( $# == 0 )); then
    if ! selected=$(zenity --file-selection --title="분석할 동영상 선택" --filename="$app_dir/video/"); then
        exit 0
    fi
    set -- --video "$selected"
fi
exec "$venv/bin/python" "$app_dir/video_scanner.py" "$@"
