#!/usr/bin/env bash
# TensorRT 11.4.1(CUDA 13.4 빌드) → 10.16.2(CUDA 13.2 빌드) 다운그레이드
# 실행: sudo bash /home/jetson/cho/bench/install_trt10.sh
#
# apt 시뮬레이션(apt-get -s --allow-downgrades)으로 먼저 검증함:
#   0 upgraded, 6 newly installed, 16 downgraded, 1 to remove(libnvinfer-cmake-dev)
#   → TensorRT 계열만 바뀌고 다른 패키지는 영향 없음.
# 주의: 11.4.1로 만든 .engine 파일은 10.16.2에서 로드되지 않으므로 엔진을 다시 만들어야 한다.
# 'apt autoremove'는 실행하지 말 것 (남는 libnvinfer11 계열 외 다른 고아 패키지까지 지울 수 있음).
set -euo pipefail

V=10.16.2.10-1+cuda13.2
PKGS="libnvinfer-bin libnvinfer-dev libnvinfer-dispatch-dev libnvinfer-dispatch10 libnvinfer-headers-dev libnvinfer-headers-plugin-dev libnvinfer-headers-python-plugin-dev libnvinfer-lean-dev libnvinfer-lean10 libnvinfer-plugin-dev libnvinfer-plugin10 libnvinfer-safe-headers-dev libnvinfer-vc-plugin-dev libnvinfer-vc-plugin10 libnvinfer10 libnvonnxparsers-dev libnvonnxparsers10 python3-libnvinfer python3-libnvinfer-dev python3-libnvinfer-dispatch python3-libnvinfer-lean tensorrt"

apt-get install -y --allow-downgrades $(for p in $PKGS; do printf '%s=%s ' "$p" "$V"; done)

# apt upgrade가 다시 11.4.1로 올리지 않도록 고정
apt-mark hold $PKGS

echo "--- 설치 결과"
dpkg -l | awk '/^ii/ && ($2 ~ /^(tensorrt|libnvinfer10|python3-libnvinfer)$/){print $2, $3}'

# ---- 되돌리기 (11.4.1로 복귀) ----
#   apt-mark unhold $PKGS
#   apt-get install -y --allow-downgrades $(for p in $(echo $PKGS | sed 's/10\b/11/g'); do printf '%s=11.4.1.31-1+cuda13.4 ' "$p"; done)
