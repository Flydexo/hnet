#!/usr/bin/env bash
# Continue the unshuffled hg38 ablation, excluding its entire 10,800-batch prefix.
set -euo pipefail
export HNET_JOB_TIMEOUT=${HNET_JOB_TIMEOUT:-90m}
exec bash "$(dirname "$0")/train_hf_job.sh" "$@" -- \
    resume_pre_decay=/hnet-bucket/hnet-runs/20261219T132805Z-9dd2fb9c-HtEfCpar/pre-decay-9900.pt \
    mup.enabled=false \
    seed=0 data.batch_size=16 data.train_split=train data.skip_filtered_prefix=172800 \
    data.revision=d4fe3fbf322917a17b2c35b4e0c6c49e7c94b4bf \
    optimizer.lr=0.003 optimizer.steps=20000 optimizer.warmup=0 optimizer.lr_decay=0.2 \
    optimizer.ablation_interval=0 optimizer.test_steps=400 profiling.enabled=false \
    "trackio.run_name=resume-20k-bs16-$(date -u +%Y%m%dT%H%M%SZ)"
