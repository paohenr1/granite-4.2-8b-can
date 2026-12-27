#!/usr/bin/env bash
set -euo pipefail
nvidia-smi
git rev-parse HEAD
apt-get update -qq && apt-get install -y -qq libnuma1 libgl1 libglib2.0-0
python -m pip install --quiet uv
for env in inference tuning; do
  uv venv --python 3.12 "outputs/gpu-env/$env"
  uv pip install --only-binary :all: --python "outputs/gpu-env/$env/bin/python" -r "gpu/$env.txt"
  uv pip check --python "outputs/gpu-env/$env/bin/python"
done
for stage in base train merged compress w4a16; do
  case "$stage" in
    train|compress) env=tuning ;;
    *) env=inference ;;
  esac
  "outputs/gpu-env/$env/bin/python" -u -m gpu.smoke "$stage"
done
