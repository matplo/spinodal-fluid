#!/usr/bin/env bash
# D1 job (WP10c): build the branch (CUDA), run spf_collide + spf_sample on events 0-4 of a 3 A GeV SMASH event list, then the afterburner tests.
# Variables (no tool paths are hard-coded): SPF_REPO (git url), SPF_BRANCH, SPF_SMASH (smash executable), MAMBA (micromamba executable),
# MAMBA_ROOT_PREFIX, EOS_TAR, OSC_TAR (archive that holds smash/e3/smash_data/particle_lists.oscar), NEV, NS.
# Output in ./d1_out (small files only; the surface .bin files are deleted after sampling).
set -eo pipefail
NEV=${NEV:-5}; NS=${NS:-10}
W=$PWD
archive_out() { cd "$W"; tar czf d1_out.tar.gz d1_out 2>/dev/null || true; }
trap archive_out EXIT
git clone -q --branch "$SPF_BRANCH" "$SPF_REPO" repo
cd repo
mkdir -p data/eos/generated
tar xzf "$W/$EOS_TAR" -C data/eos/generated --exclude='._*'
rm -f data/eos/generated/._* ; ls data/eos/generated
mkdir -p "$W/oscar"; tar xzf "$W/$OSC_TAR" -C "$W/oscar" --wildcards '*smash/e3/smash_data/particle_lists.oscar' --exclude='._*'
OSC=$(find "$W/oscar" -name particle_lists.oscar | head -1); echo "oscar: $OSC"
cat > "$W/build.sh" <<'EOS'
set -eo pipefail
cd repo
cmake --preset cuda-turing75 -G Ninja > ../cmake.log 2>&1
cmake --build --preset cuda-turing75 --target spf_collide spf_sample > ../build.log 2>&1
EOS
cd "$W"
MAMBA_ROOT_PREFIX=$MAMBA_ROOT_PREFIX $MAMBA run -n spf-cuda bash build.sh
cd repo
B=build/cuda-turing75
ls $B/spf_collide $B/spf_sample
OUT=$W/d1_out; mkdir -p $OUT
CF="--config config/collisions/common.json --config config/collisions/e3.json --config config/collisions/t_init_fixed.json"
export OMP_PROC_BIND=false
t0=$(date +%s.%N)
$B/spf_collide --out $OUT/runs $CF ic.oscar_path="$OSC" eos.model=table_two_phase run.event_first=0 run.n_events=$NEV > $OUT/collide.log 2>&1
t1=$(date +%s.%N); echo "collide wall $(awk "BEGIN{print $t1-$t0}") s for $NEV events"
for ((e = 0; e < NEV; e++)); do
  EV=$(printf "event_%03d" $e)
  s0=$(date +%s.%N)
  $B/spf_sample --surface $OUT/runs/$EV/$EV --out $OUT/sampler/$EV sampler.n_samples=$NS sampler.threads=16 \
      sampler.species=eos_consistent sampler.conservation=global_B_Q sampler.global_method=exact_counts > $OUT/sampler_$EV.log 2>&1
  s1=$(date +%s.%N); echo "sample $EV wall $(awk "BEGIN{print $s1-$s0}") s"
  rm -f $OUT/runs/$EV/*.surface.bin
done
ls -la $OUT/runs/event_000 | head -20
# Python with numpy for the afterburner
if ! python3 -c "import numpy" 2>/dev/null; then
  MAMBA_ROOT_PREFIX=$MAMBA_ROOT_PREFIX $MAMBA create -y -q -n spf-py -c conda-forge --override-channels python=3.12 numpy
  PY="env MAMBA_ROOT_PREFIX=$MAMBA_ROOT_PREFIX $MAMBA run -n spf-py python"
else PY=python3; fi
export SPF_SMASH
T=tools/afterburner
cd $W/repo
# A1-A3 (three modes on all events), timing with all cores
$PY $T/test_afterburner.py --sampler-root $OUT/sampler --events $(seq 0 $((NEV-1))) --out $OUT/ab --json $OUT/tests_A1_A3.json 2>&1 | tee $OUT/tests.log
# A5: one event, full mode, one core (single-core wall per sample) and with all cores
for J in 1 19; do
  a0=$(date +%s.%N)
  $PY $T/spf_afterburner.py --sampler-dir $OUT/sampler/event_000 --out $OUT/ab_time_j$J afterburner.mode=full afterburner.jobs=$J
  a1=$(date +%s.%N); echo "afterburner event_000 full jobs=$J wall $(awk "BEGIN{print $a1-$a0}") s"
done
# end-time study: full mode, end time 150 fm after the last formation time (collision counts after t_last + dt, dt up to 100 fm)
for ((e = 0; e < NEV; e++)); do
  EV=$(printf "event_%03d" $e)
  $PY $T/spf_afterburner.py --sampler-dir $OUT/sampler/$EV --out $OUT/ab_endtime/$EV afterburner.mode=full afterburner.end_time_after_last_fm=150
done
# variants: skyrme + symmetry potentials, electromagnetic decays on (event 0)
$PY $T/spf_afterburner.py --sampler-dir $OUT/sampler/event_000 --out $OUT/ab_skyrme afterburner.mode=full afterburner.potentials=skyrme_symmetry || echo "skyrme variant failed"
$PY $T/spf_afterburner.py --sampler-dir $OUT/sampler/event_000 --out $OUT/ab_em afterburner.mode=decays_only afterburner.em_decays=on || echo "em variant failed"
nproc > $OUT/nproc.txt; git rev-parse HEAD > $OUT/head.txt
cd $W
# keep only small files
find $OUT -name 'smash_out' -prune -o -type f -size +60M -print
