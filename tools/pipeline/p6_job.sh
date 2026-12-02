#!/usr/bin/env bash
# WP10d GPU-node job: clone the branch, build the CUDA preset, run the test suite and the pipeline throughput measurement P6
# (3 A GeV central, EoS table_two_phase and table_maxwell, eps_sw 2, 3, 4 eps_s, K = 5, 10 initial states = 60 units), once with one fluid run
# on the GPU and with two and three concurrent fluid runs per GPU.
# Inputs staged in the job directory: eos_finite_T_tables.tar.gz (EoS tables) and stageB_pilot_outputs.tar.gz (SMASH 3 A GeV pilot list).
# Run as: MM=<micromamba executable> MAMBA_ROOT_PREFIX=<root> micromamba run -n spf-cuda bash p6_job.sh
# Optional: BRANCH (default d3-pipeline), REPO (default the public repository URL).
set -eo pipefail
W=$PWD
MM="${MM:?set MM to the micromamba executable}"
BRANCH=${BRANCH:-d3-pipeline}
REPO=${REPO:-https://github.com/matplo/spinodal-fluid.git}
git clone -q --branch "$BRANCH" "$REPO" ./src
git -C src log --oneline -1
mkdir -p src/data/eos/generated
tar xzf eos_finite_T_tables.tar.gz -C src/data/eos/generated
find src/data/eos/generated -name '._*' -delete
tar xzf stageB_pilot_outputs.tar.gz smash/e3/smash_data/particle_lists.oscar
find smash -name '._*' -delete
OSC=$W/smash/e3/smash_data/particle_lists.oscar
"$MM" create -y -q -p ./pyenv -c conda-forge python=3.12 numpy h5py
./pyenv/bin/python -c "import numpy, h5py; print('numpy', numpy.__version__, 'h5py', h5py.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
cd src
cmake --preset cuda-turing75 -G Ninja > ../build_config.log 2>&1
cmake --build --preset cuda-turing75 > ../build.log 2>&1
echo "build ok"; tail -2 ../build.log
set +e
ctest --preset cuda-turing75 --output-on-failure > ../ctest.log 2>&1
echo "ctest exit $?" | tee ../ctest_exit.log
tail -6 ../ctest.log
build/cuda-turing75/tests/spf_tests -tc="P1*,C*,T10a.7*" > ../p1_c_tests.log 2>&1
echo "P1/C/T10a.7 tests exit $?"; grep -E "test cases|assertions" ../p1_c_tests.log
$W/pyenv/bin/python tools/pipeline/test_pipeline.py > ../pytests.log 2>&1
echo "python tests exit $?"; grep -E "^\[P|^OK|FAILED|Ran" ../pytests.log
set -e
# ---- P6
SC=$W/p6_scenario.json
cat > "$SC" <<EOF
{
  "name": "p6_e3_central",
  "energy_gev": 3.0,
  "centrality": {"label": "central", "b_fm": 0.0, "note": "placeholder: the SMASH events of the pilot are b = 0"},
  "eos": ["table_two_phase", "table_maxwell"],
  "eps_sw": [2, 3, 4],
  "corona": "core_corona",
  "n_samples": 5,
  "initial_states": {"ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]},
  "smash": {"oscar_path": "$OSC"},
  "afterburner": {"mode": "off"},
  "seed": 1,
  "split": {"rule": "hash", "fractions": [0.7, 0.15, 0.15], "seed": 1},
  "chunk_states": 5,
  "spf": {"bin": "$W/src/build/cuda-turing75", "configs": ["config/collisions/common.json", "config/collisions/e3.json", "config/collisions/t_init_fixed.json"], "overrides": [], "block_events": 5},
  "resources": {"gpus": [0], "fluid_per_gpu": 1, "sampler_threads": 8}
}
EOF
export OMP_PROC_BIND=false
for NPG in 1 2 3; do
  set +e
  $W/pyenv/bin/python tools/pipeline/run_units.py "$SC" --work "$W/work_g$NPG" --out "$W/out_g$NPG" --fluid-per-gpu $NPG --monitor > "$W/pipeline_g$NPG.log" 2>&1
  echo "pipeline fluid_per_gpu=$NPG exit $?"
  set -e
  tail -3 "$W/pipeline_g$NPG.log"
  cat "$W/work_g$NPG/run_report.json"
done
# resumability on the real chain: a second invocation must find everything done
$W/pyenv/bin/python tools/pipeline/run_units.py "$SC" --work "$W/work_g3" --out "$W/out_g3" --fluid-per-gpu 3 | tail -3
# sampler preparation alone: exact against tabulated on the surface of one event (surface file route)
build/cuda-turing75/spf_collide --out "$W/prep_event" --config config/collisions/common.json --config config/collisions/e3.json --config config/collisions/t_init_fixed.json ic.oscar_path="$OSC" eos.model=table_two_phase run.n_events=1 particlisation.sample_in_place=false > "$W/prep_event.log" 2>&1
for M in exact tabulated; do
  for TH in 8 20; do
    build/cuda-turing75/spf_sample --surface "$W/prep_event/event_000/event_000" --out "$W/prep_$M$TH" sampler.n_samples=5 sampler.seed=7 sampler.threads=$TH sampler.mu_method=$M > /dev/null
    cp "$W/prep_$M$TH/sampled.json" "$W/prep_${M}_${TH}thr.json"
  done
done
rm -rf "$W/prep_event"/event_000/*.surface.bin
cd "$W"
mkdir -p ret
for NPG in 1 2 3; do
  mkdir -p ret/g$NPG
  cp work_g$NPG/run_report*.json work_g$NPG/units.jsonl work_g$NPG/run.log work_g$NPG/monitor.csv ret/g$NPG/ 2>/dev/null || true
  cp work_g$NPG/failed.jsonl ret/g$NPG/ 2>/dev/null || true
done
cp out_g3/*.h5 ret/ 2>/dev/null || true
cp prep_*thr.json ret/ 2>/dev/null || true
cp ctest.log ctest_exit.log p1_c_tests.log pytests.log build.log p6_scenario.json pipeline_g1.log pipeline_g2.log ret/
du -sb out_g1 out_g2 out_g3 | tee ret/dataset_bytes.txt
rm -rf src pyenv smash work_g*/raw work_g*/tmp
ls -lh ret || true
