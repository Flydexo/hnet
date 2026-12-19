#!/usr/bin/env bash
# One 9,900-step shared path and nine 100-step decays on disjoint batches.
set -euo pipefail
export HNET_JOB_TIMEOUT=${HNET_JOB_TIMEOUT:-90m}
exec bash "$(dirname "$0")/train_hf_job.sh" "$@" -- \
    seed=0 data.batch_size=16 data.train_split=train \
    optimizer.lr=0.003 optimizer.steps=10000 optimizer.warmup=0.1 \
    optimizer.lr_decay=0.01 optimizer.ablation_interval=1000 optimizer.test_steps=400 \
    profiling.enabled=false "trackio.run_name=token-ablation-bs16-$(date -u +%Y%m%dT%H%M%SZ)"
