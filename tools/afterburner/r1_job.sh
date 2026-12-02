#!/usr/bin/env bash
# R1 job (WP10c follow-up): start-up cost of the SMASH afterburner. CPU only. No tool paths hard-coded.
# Variables: SPF_REPO, SPF_BRANCH, SPF_SMASH, MAMBA, MAMBA_ROOT_PREFIX, SAMPLER_TAR (archive with sampler/event_NNN/sampled.{oscar,json}).
set -eo pipefail
W=$PWD
archive_out() { cd "$W"; tar czf r1_out.tar.gz r1_out 2>/dev/null || true; }
trap archive_out EXIT
git clone -q --branch "$SPF_BRANCH" "$SPF_REPO" repo
mkdir -p r1_out; tar xzf "$SAMPLER_TAR" -C r1_out
OUT=$W/r1_out
if ! python3 -c "import numpy" 2>/dev/null; then
  $MAMBA create -y -q -n spf-py -c conda-forge --override-channels python=3.12 numpy 2>/dev/null || true
  PY="$MAMBA run -n spf-py python"
else PY=python3; fi
export MAMBA_ROOT_PREFIX SPF_SMASH
T=$W/repo/tools/afterburner
nproc > $OUT/nproc.txt; (cd repo && git rev-parse HEAD) > $OUT/head.txt
# 1. where does the start-up go: one SMASH run (1 event), cold cache, then warm cache; log lines with time stamps
$PY $T/bench_r1.py --sampler-root $OUT/sampler --out $OUT/bench --json $OUT/bench.json 2>&1 | tee $OUT/bench.log
# 2. regression A1 - A3 with the new default (K samples of an event in one process, shared cache)
export SPF_SMASH_CACHE=$OUT/bench/cache_warm
$PY $T/test_afterburner.py --sampler-root $OUT/sampler --events 0 1 2 3 4 --out $OUT/ab --json $OUT/tests_A1_A3.json 2>&1 | tee $OUT/tests.log
# 3. keep the SMASH logs of the profiling runs
mkdir -p $OUT/logs; cp $OUT/bench/cold/smash_work/chunk_000/smash.log $OUT/logs/cold.log; cp $OUT/bench/fill/smash_work/chunk_000/smash.log $OUT/logs/fill.log || true
cp $OUT/bench/w10_full/smash_work/chunk_000/smash.log $OUT/logs/warm_k10_full.log; cp $OUT/bench/w1_full/smash_work/chunk_001/smash.log $OUT/logs/warm_k1_full.log || true
ls $OUT/bench/cache_warm | wc -l > $OUT/n_cache_files.txt; du -sh $OUT/bench/cache_warm > $OUT/cache_size.txt
rm -rf $OUT/bench/par_* $OUT/bench/cache_* 
