#!/usr/bin/env bash
# WP10e GPU-node job: clone the branch, build the CUDA preset, run the tests, run the corona-mode comparison (tools/particlisation/corona_modes.sh).
# Inputs staged in the job directory: eos_finite_T_tables.tar.gz (EoS tables) and stageB_pilot_outputs.tar.gz (SMASH 3 A GeV pilot list).
# Run as: MAMBA_ROOT_PREFIX=<root> micromamba run -n spf-cuda bash corona_job.sh
set -eo pipefail
W=$PWD
MM="${MM:?set MM to the micromamba executable}"
git clone -q --depth 1 --branch corona-modes https://github.com/matplo/spinodal-fluid.git ./src
git -C src log --oneline -1
mkdir -p src/data/eos/generated
tar xzf eos_finite_T_tables.tar.gz -C src/data/eos/generated
find src/data/eos/generated -name '._*' -delete
ls -l src/data/eos/generated
tar xzf stageB_pilot_outputs.tar.gz smash/e3/smash_data/particle_lists.oscar
find smash -name '._*' -delete
ls -l smash/e3/smash_data/
"$MM" create -y -q -p ./pyenv -c conda-forge python=3.12 numpy
./pyenv/bin/python -c "import numpy; print('numpy', numpy.__version__)"
cd src
cmake --preset cuda-turing75 -G Ninja > ../build_config.log 2>&1
cmake --build --preset cuda-turing75 > ../build.log 2>&1
echo "build ok"; tail -2 ../build.log
set +e
ctest --preset cuda-turing75 --output-on-failure > ../ctest.log 2>&1
echo "ctest exit $?" | tee ../ctest_exit.log
tail -5 ../ctest.log
build/cuda-turing75/tests/spf_tests -tc="C*" > ../c_tests.log 2>&1
echo "C tests exit $?"; grep -E "^\[C[0-9]\]|test cases|assertions" ../c_tests.log
set -e
export CORONA_OUT=$W/corona_out
G=$(date +%s)
bash tools/particlisation/corona_modes.sh build/cuda-turing75 "$W/smash/e3/smash_data/particle_lists.oscar" "$W/pyenv/bin/python" 0 5 10 16 > ../corona_modes.log 2>&1 || { tail -30 ../corona_modes.log; exit 1; }
echo "comparison wall $(( $(date +%s) - G )) s"; tail -12 ../corona_modes.log
cd "$W"
mkdir -p ret
(cd corona_out && find runs samples census \( -name 'summary.json' -o -name '*.surface.json' -o -name 'sampled.json' -o -name 'census.json' -o -name 'run_index.json' \) -print0 | tar czf "$W/ret/corona_jsons.tgz" --null -T -)
cp corona_out/corona_modes.json ret/
cp corona_out/timing/collide_*.log ret/ 2>/dev/null || true
rm -rf src pyenv smash tmp corona_out/samples corona_out/runs
ls -lh ret build.log ctest.log || true
