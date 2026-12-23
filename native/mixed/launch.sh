#!/usr/bin/env bash
set -euo pipefail
bundle=$(COPYFILE_DISABLE=1 tar -czf - native/{*.h,*.cpp,*.cu,CMakeLists.txt,arc/decode.h,mixed/job.sh,arc/data.py} | base64 | tr -d '\n')
hf jobs run --flavor a10g-small --timeout 56m --detach -e "BUNDLE=$bundle" -e "RUN=$1" \
  -v hf://buckets/flydexo/hnet-arc-runs:/bucket -- docker.io/pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel \
  bash -c 'set -eo pipefail; cd "$(mktemp -d)"; echo "$BUNDLE" | base64 -d | tar xz; unset BUNDLE; bash native/mixed/job.sh'
