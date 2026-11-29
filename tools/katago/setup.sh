#!/usr/bin/env bash
# KataGo v1.18.1 (OpenCL) + human SL network b18c384nbt-humanv0 into .cache/katago (gitignored) for goid.kgh
set -euo pipefail
cd "$(dirname "$0")/../.."
K=.cache/katago; mkdir -p $K/bin $K/logs $K/home
[ -x $K/bin/katago ] || { curl -sSL -o $K/katago-opencl.zip https://github.com/lightvector/KataGo/releases/download/v1.18.1/katago-v1.18.1-opencl-linux-x64.zip; unzip -o -q $K/katago-opencl.zip -d $K/bin; }
[ -f $K/b18c384nbt-humanv0.bin.gz ] || curl -sSL -o $K/b18c384nbt-humanv0.bin.gz https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz
sha256sum $K/bin/katago $K/b18c384nbt-humanv0.bin.gz
