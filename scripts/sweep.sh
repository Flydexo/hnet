mkdir -p outputs/batch-size-sweep

for bs in 8 16 32 64; do
    name="bs-$bs"
    logfile="outputs/batch-size-sweep/$name.log"

    steps=$((32000 / bs))
    test_steps=$((6400 / bs))

    if test -e "$logfile"; then continue; fi

    echo "$name"
    bash scripts/train_hf_job.sh flydexo/hnet-ema $name -- \
        seed=0 \
        "trackio.run_name=$name" \
        optimizer.lr=0.005 \
        optimizer.steps=$steps \
        optimizer.test_steps=$test_steps \
        data.batch_size=$bs \
        profiling.enabled=false \
        > "$logfile" 2>&1 || { tail -5 "$logfile"; exit 1; }

    grep 'Job started with ID' "$logfile"
done
