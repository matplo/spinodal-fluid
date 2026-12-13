# Dataset pipeline (WP10d)

Produces classifier-ready datasets of final-state point clouds: for every SMASH initial state, a fluid run for every equation of state and switching
density, K Cooper-Frye samples of each run, an optional afterburner, one HDF5 file per chunk of initial states. The surface files (about 150 MB per run) are
never stored. Decisions S38 (in-place sampling, seeds), S39 (dataset format, views, split, export) and S40 (driver, resumability, resources) in
`docs/decisions_spinodal.md`; tests in `docs/validation.md`, section WP10d.

```
scenario.json --> SMASH events (existing OSCAR list or generated)
       |
       +--> for every initial state x EoS x eps_sw  ("unit"):
              spf_collide  (GPU: initial state, corona split, fluid, switching surface)
                 --> in the same process: sampler (CPU threads), K samples, OSCAR2013 + JSON      [S38]
              afterburner hook (mode "off" = pass-through)                                        [Sect. 4]
              ingest: particles, event table, truth from the fluid observables --> units/<unit>.h5   [S39]
       +--> chunks: <out>/<name>_chunkNNNN.h5 (all units of chunk_states initial states)
       +--> export_omnilearned.py: ROOT/custom/{train,val,test}/*.h5                                [Sect. 8]
```

## 1. In-place sampling (S38)

`spf_collide` with `particlisation.sample_in_place = true` (default) keeps the surface elements in host memory (`SurfaceFinder` collects them next to
the optional file; `particlisation.keep_surface_file = true` writes the `.surface.bin/.json` as well), hands them to the sampler library
(`include/spf/particlisation/run.hpp`, the same function `spf_sample` calls) when the surface is closed, and writes `<event dir>/sampled.oscar` and
`<event dir>/sampled.json` (`sampler.output_prefix`; corona appended as in `spf_sample`; the corona file is read from `<output dir>/event_NNN.corona.oscar`).
`summary.json` gets the block `sampling` (status, seed base, seconds of preparation, sampling and writing). A sampler failure or exception sets the event
status to `sampling_failed` / `sampling_error` (exit code 3, retried with `run.retry_failed`). The file route stays available
(`particlisation.sample_in_place = false`, then `spf_sample --surface ...`); the old scripts that need the surface file set it. In-place sampling needs
`particlisation.surface.method = isoenergy` (one surface per event).

For the same `sampler.seed` and the same surface both routes give byte-identical particle lists (test P1).

**Seed rule.** The sampler derives the seed of sample j of event e from `sampler.seed` with three chained splitmix64 mixes (`derive_seed(base, e, j)`).
The pipeline sets `sampler.seed = config_seed(scenario seed, EoS label, eps_sw)` (`tools/pipeline/pipeline_common.py`: splitmix chain over the scenario seed,
the first 8 bytes of sha256("eos:" + label) and round(1000 eps_sw), reduced to 63 bits). The seed of a sample is therefore a pure function of
(scenario seed, initial-state id = SMASH event number, EoS label, eps_sw, sample index): reproducible, and different for every configuration, so samples of
different EoS or eps_sw from the same initial state are statistically independent. `pipeline_common.derive_seed` is checked against the seed stored in
`sampled.json` (test `SeedAndSplitRules`). Every event table row stores its seed.

**Cost of the sampling stage.** The time of the in-place sampling is the preparation of the sampler (chemical potential, densities and acceptance of every surface element), not the K draws.
`sampler.mu_method = tabulated` (default, decision S38 (R1)) replaces the per-element root search by Chebyshev tables built once per process and validated against the exact quadrature; `exact` is the reference.
The tables are shared by the events of one `spf_collide` process, so a block of several initial states per process (`spf.block_events`) amortises the one-off building. `sampled.json` holds the phase times
(`preparation.seconds`) and the number of elements that used the tables.

## 2. Running a scenario on one GPU node

```sh
cmake --preset cuda-turing75 -G Ninja && cmake --build --preset cuda-turing75          # data/eos/generated must hold the EoS tables
python3 tools/pipeline/run_units.py my_scenario.json --work run1/work --out run1/dataset \
        --bin build/cuda-turing75 --gpus 0 --fluid-per-gpu 2 --sampler-threads 8 --monitor
```

Python 3.9+ with numpy and h5py (PyYAML for `.yaml` scenarios). The driver launches `spf_collide` processes (one per block of at most
`spf.block_events` consecutive initial states of one (EoS, eps_sw) configuration), pinned with `CUDA_VISIBLE_DEVICES`; `--fluid-per-gpu N` runs N of them
concurrently on each listed GPU (the sampler and the ingestion of one process use CPU cores while the GPU serves the others); `--sampler-threads` is both
`sampler.threads` and `OMP_NUM_THREADS` of the process. Without `--gpus` the processes run on the build's CPU backend.

Work directory: `units/<unit>.h5` (finished units, written atomically; a unit is `s<state>_<EoS>_sw<eps>`), `raw/` (spf_collide event directories, deleted
after ingestion unless `--keep-raw`), `run.log` (one line per unit), `units.jsonl` (per unit: status, wall time, stage times, bytes, particles),
`failed.jsonl`, `monitor.csv` (`--monitor`: CPU % and GPU % / memory every 2 s), `run_report.json` and `run_report_<time>.json`.

**Resuming.** Start the same command again. Finished units are skipped; event directories that a killed run left in `raw/` with a complete `summary.json`
are ingested before anything is recomputed; the remaining units are run (an event that was killed has no `summary.json` and starts again). Failed units are
retried unless `--no-retry`. Exit code 0 when every unit is done, 3 when some unit failed (reason in `failed.jsonl`: fluid status, sampling status,
afterburner, ingestion), 1 on an error. SIGINT/SIGTERM stop the children. Chunk files are (re)written when all units of the chunk are done.
`--merge-only` only merges.

## 3. Scenario file (JSON, or YAML)

```json
{ "name": "e3_central", "energy_gev": 3.0,
  "centrality": {"label": "central", "b_fm": 0.0, "note": "placeholder"},
  "eos": ["table_two_phase", "table_maxwell"],       // labels; label -> ["eos.model=<label>"] unless "eos_models" gives other key=value lists
  "eos_models": {"crossover": ["eos.model=<model of package D2>"]},
  "eps_sw": [2, 3, 4],                               // particlisation.eps_sw_eps_s
  "corona": "core_corona",                           // core_corona | thermal | keep  (particlisation.corona.mode, S31)
  "n_samples": 5,                                    // K = sampler.n_samples
  "initial_states": {"ids": [0, 1, 2]},              // or {"first": 0, "n": 10}; ids are the event numbers of the OSCAR list
  "smash": {"oscar_path": "/path/particle_lists.oscar"},   // or {"generate": {"smash_exe": ..., "wrapper": ..., "seed": 1}} (tools/collisions/gen_events.py)
  "afterburner": {"mode": "off"},                    // Sect. 4
  "seed": 1,
  "split": {"rule": "hash", "fractions": [0.7, 0.15, 0.15], "seed": 1},
  "acceptance": {"y_max": 1.0, "pt_min": 0.05, "pt_max": 3.0, "drop_pdg": [2112, -2112, 111]},
  "chunk_states": 5,                                 // initial states per HDF5 chunk file
  "spf": {"bin": "build/cuda-turing75", "configs": ["config/collisions/common.json", "config/collisions/e3.json", "config/collisions/t_init_fixed.json"],
          "overrides": ["grid.dx_fm=0.2"], "block_events": 5},
  "resources": {"gpus": [0], "fluid_per_gpu": 2, "sampler_threads": 8} }
```

**EoS entries (S41).** An entry of `eos` is a string (as above) or an object `{"model": <fluid EoS>, "sampler_thermo_table": <table>, "label": <unique name>}`. `model` is `eos.model` of the fluid run;
`sampler_thermo_table` (optional) makes the sampler take T and mu_B of every surface element from another EoS table (`sampler.thermo_table_path`, `docs/particlisation_format.md` Sect. 4.8): an EoS model name
(`table_two_phase`, `table_maxwell`, `table_crossover`, resolved through `eos.table_path_<model>` like the fluid's tables) or a table stem / `.json` path (environment variables such as `$SPF_TABLES` are expanded);
`label` names the combination (default: `model`, or `<model>_Ts_<table>` with a sampling table). Labels are unique, may contain letters, digits, `_`, `.` and `-`, and are used for unit names, seeds
(`config_seed`), the `eos_label` column and the `configs/<label>_sw<eps>` groups, so every combination is a separate group that readers select by label. The scenario stored in the dataset has `eos` = the labels
(as before) and `eos_entries` = the full entries (`Dataset.eos_entries()`); each config group records `eos_model`, `sampler_thermo_table`, `sampler_thermo_table_path`, `sampler_thermo_table_sha256`, and `config_used` holds
`sampler.thermo_table_path`. String-only scenarios and existing datasets are unchanged. `smash.oscar_path` expands environment variables. The 2 x 2 design of the sampling-table test:

```json
"eos": ["table_two_phase",
        {"model": "table_two_phase", "sampler_thermo_table": "table_crossover",  "label": "two_phase_Tcrossover"},
        {"model": "table_crossover", "sampler_thermo_table": "table_two_phase", "label": "crossover_Ttwo_phase"},
        "table_crossover"]
```

(`tools/pipeline/scenarios/e3_central_thermo2x2_sw4.json`: 3 A GeV central, eps_sw = 4, K = 5, afterburner full, the first 200 initial states of `$SPF_PIPELINE_OSCAR`.)
Note that the seed of a unit follows its label, so the four combinations sample with independent random numbers.

"centrality" is a placeholder: the pilot SMASH lists are central (b = 0); the impact parameter of every event is read from the OSCAR end line and stored.
Examples: `tools/pipeline/scenarios/`.

## 4. Afterburner hook (interface for package D1)

`tools/pipeline/afterburner_hook.py`, `run_afterburner(cfg, oscar_in, workdir, seed) -> (oscar_out, info)`; `cfg = scenario["afterburner"]`.

* `mode = "off"` (default): pass-through, nothing is run.
* any other mode: `cfg["command"]`, a list of arguments with the placeholders `{input} {output} {seed} {config} {workdir}`, is run in `cfg["cwd"]`.
  Contract: input is the sampler OSCAR2013 file of the unit (K event blocks, thermal particles then corona, columns `t x y z mass p0 px py pz pdg ID charge`);
  the output is an OSCAR2013 file with the same columns and the same number of event blocks in the same order, block i being the final state of input block i; particles
  that exist in the input keep their ID; particles created by the afterburner have IDs that do not occur in the input block; exit code 0; optional `{output}.json`
  (free-form, stored in the unit log). `{seed}` is a 64-bit integer, different for every unit.
* Origin flag of the dataset (`particles/origin`): 0 thermal, 1 corona, 2 produced by the afterburner; thermal and corona are decided from the IDs of the
  sampler list (`thermal_range` of the sample summary), everything else is 2. With mode "off" no particle has origin 2.
* A non-zero exit or a missing output marks the unit failed (stage afterburner). The mode and the runner's summary are stored in the config group of the dataset.

**Built-in runner (integration of D1):** with `afterburner.mode` = `full` or `decays_only` and no `afterburner.command`, the hook calls
`tools/afterburner/spf_afterburner.py` in-process (SMASH from `afterburner.smash` or `SPF_SMASH`, tabulation cache from `afterburner.cache_dir` or
`SPF_SMASH_CACHE`, all other `afterburner.*` keys as in `docs/afterburner.md`). SMASH re-assigns particle IDs, so the origin flag is taken from the runner's
provenance arrays: 0 thermal, 1 corona, 2 mixed ancestry or produced by the afterburner, 3 unknown (`events/n_afterburner` counts codes 2 and 3).
An external runner can still be named in `afterburner.command` (for example `["python3", "tools/afterburner/run_afterburner.py", "--input", "{input}", "--output", "{output}", "--seed", "{seed}"]`);
if its call differs from this contract, a small wrapper script is enough. Not exercised in this package (D1 was not merged): only mode "off" is tested.

## 5. Dataset format (S39)

One HDF5 file per chunk (`schema = spf_pipeline_dataset`, `schema_version = 1`); writer and reader: `tools/pipeline/dataset.py`.

| group / dataset | content |
|---|---|
| `particles/{px,py,pz,E,mass}` | float32, GeV, concatenated over events; frame of the fluid run (collision frame) |
| `particles/{pdg,charge,baryon,origin}` | int32; baryon number from the PDG code; origin 0 thermal, 1 corona, 2 afterburner (mixed ancestry or produced), 3 unknown |
| `events/offset`, `events/n_particles` | CSR index: event i = `particles[offset[i] : offset[i] + n_particles[i]]` |
| `events/state_id, eos_id, eos_label, eps_sw, e_lab_gev, impact_fm, sample, seed, split, surface_closed, unit` | identification: initial-state id (SMASH event number), EoS (label, index in the scenario list), switching density [eps_s], beam energy, impact parameter, sample index, sampler seed of the sample, split (0 train / 1 val / 2 test) |
| `events/n_total, n_thermal, n_corona, n_afterburner, n_p, n_pbar, n_n, n_nbar, n_pip, n_pim, n_pi0, n_Kp, n_Km, B_net, Q_net` | multiplicities (all particles of the sample), net baryon number and charge |
| `events/truth_mom5_max, truth_mom7_max` | maximum over the recorded times of the normalised density moment <D^N>/<D>^N, N = 5, 7 (`observables.csv`; D from `obs.moment_density`) |
| `events/truth_enh5, truth_enh7` | maximum enhancement of the moment relative to the first record (`summary.json` `max_enhancement`) |
| `events/truth_clumps_max, truth_clumps_end` | number of clumps (cells above `obs.clump_rho_min_rho_s`), maximum over the times of `obs.hist_times_fm` and value at the last of them |
| `events/truth_t_end_fm, truth_t_fluid_end_fm` | end of the fluid run (surface closed) and first time all cells have eps < `obs.fluid_end_eps_eps_s` eps_s (NaN if not reached) |
| `configs/<EoS>_sw<eps>` | attributes: `config_used` (full configuration echo, JSON), `eos_table_sha256`, `code_version` (git describe of the build), `backend`, `sampler_seed_base`, `corona_mode`, `afterburner` |
| root attributes | `scenario` (JSON), `afterburner`, `acceptance`, `split_rule`, `eos_labels` |

The truth values belong to the fluid run (identical for the K samples of a unit). The corona hadrons are one realisation per initial state: identical in the K
samples and in every EoS of the same initial state (a classifier cannot use them to tell the EoS apart, and a model that memorises the initial state sees them as a
fingerprint, hence the split by initial state). Corona resonances (Delta, N*, ...) are not decayed without an afterburner.

**Views at read time** (`Dataset.event(i, view, **acceptance)`): `"all"` returns every particle; `"detectable"` removes the PDG codes in `drop_pdg` (default neutrons,
antineutrons and pi0) and keeps |y| <= `y_max`, `pt_min` <= pT <= `pt_max` (defaults 1.0, 0.05, 3.0 GeV: placeholders to be set for the detector of interest;
rapidity from E and pz in the collision frame). Overrides per call or in the scenario (`acceptance`, stored in the file).

**Split by initial state.** `split` is a function of the initial-state id only, so all samples and all configurations of one initial state are in the same split. Rule
`hash` (default): u = sha256-64("split:<seed>:<id>") / 2^64, train if u < f_train, val if u < f_train + f_val, else test: stable when states are added, but a small number of
states can give an unbalanced split. Rule `rank`: the states of the scenario are sorted by that hash and cut at the cumulative fractions (every split gets a state for n >= 3):
balanced, but the assignment changes when the list of states changes. Python: `pipeline_common.split_of_state`, `split_rank`.

Size (measured, docs/validation.md WP10d P6): see there.

## 6. Reading

```python
import sys; sys.path.insert(0, "tools/pipeline"); import dataset as ds
d = ds.Dataset("dataset/e3_central_chunk0000.h5")
idx = d.select(split="train", eos="table_maxwell", eps_sw=4)
p = d.event(idx[0], view="detectable")      # dict of arrays: px py pz E mass pdg charge baryon origin
d.table["truth_clumps_max"][idx]            # event table
```

## 7. Resources and the plan for a node with 4 GPUs and 64 cores

Measured on the 1-GPU node (docs/validation.md): the fluid run and the surface finder use the GPU; the sampler, the corona split, the observables histograms and the ingestion use the CPU. Plan:

* One driver per node: `--gpus 0,1,2,3 --fluid-per-gpu N --sampler-threads T` with `4 N T <= 64` (for example N = 2, T = 8). GPU memory per fluid run (190 x 190 x 170 cells) is
  in `units.jsonl` (`peak_rss_MB` is the host memory; GPU use in `monitor.csv`); choose N so that the GPU is saturated without exceeding its memory.
* Several nodes / array jobs: every task runs `run_units.py scenario.json --work $WORK/task_$I --units-dir $SHARED/units --out $SHARED/dataset --task-index $I --task-count $N`;
  task I takes the initial states `ids[I::N]`, the per-unit files land in the shared directory, and one final `run_units.py ... --merge-only` (same scenario, `--units-dir`) writes the chunks. Template:
  `tools/pipeline/slurm_array.sh` (not run: no Slurm cluster was available for this package).
* SMASH events are generated once (`tools/collisions/gen_events.py`; the first N events of a longer list are identical to a shorter list) and shared read-only.

## 8. Export for OmniLearned (S39)

`tools/pipeline/export_omnilearned.py CHUNK.h5 ... --out ROOT --name custom --view detectable --label eos` writes `ROOT/custom/{train,val,test}/<chunk>.h5` in the layout of
the fork (github.com/matplo/omnilearned-sbi, `src/omnilearned/dataloader.py`): `data` float32 (N, M, 5) = [d_eta, d_phi, log pT, log E, species] zero-padded (a particle is present when
log pT != 0; pT is floored at 1e-6 GeV), `pid` = event label, `global` = event features. Species table (the fork's default merges p, K -> pi and n -> 130; not used here):

| id | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| species | padding | p | pbar | pi+ | pi- | K+ | K- | n | other (pi0, nbar, K0, resonances) |

Use `--use-pid --pid-idx 4 --pid-dim 9 --dataset custom` (padding index 0 of the embedding is why the table starts at 1; `custom` subtracts no label offset). The label is the EoS index
(`--label eos`), the switching density (`eps_sw`) or both (`eos_eps_sw`); the order is written to `export_info.json`. d_eta is the rapidity (`--eta pseudorapidity` available) in the
collision frame, i.e. relative to the beam axis, because there is no jet axis; d_phi is the azimuth from the x axis of the frame (the reaction plane of a central event is not observable).
**Periodicity of phi is a classifier-side issue:** d_phi = -pi and +pi are the same direction, the plain number has an artificial edge; use sin/cos of d_phi or a periodic embedding in the model. Nothing in the
exporter or the fork was changed for this. The fork builds `file_manifest.json` and `file_index.npy` itself at the first load.

## 9. Caveats

* OpenMP and CUDA fluid runs are not bit-reproducible from run to run (reductions and atomics); the Serial backend is. Particle lists are identical for a given surface and seed (P1), not for two independent fluid runs.
* Without the afterburner the final state holds unstable hadrons (corona resonances); the label of a species in the dataset is the label at particlisation.
* `config_used` stores the absolute EoS table path of the run; the table identity is `eos_table_sha256`.
