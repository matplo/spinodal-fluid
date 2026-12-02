# SMASH as hadronic afterburner (WP10c, D1)

Sect. 1 - 6: what SMASH 3.4.2's List modus does with our particle lists (read from the sources). Sect. 7: how to run the afterburner. Sect. 8: output format.
Measured tests: `docs/validation.md`, section D1. Decisions S32 - S34. All statements of Sect. 1 - 6 were read from the SMASH-3.4.2 sources (`src/listmodus.cc`, `src/include/smash/listmodus.h`, `src/propagation.cc`,
`src/include/smash/input_keys.h`, `src/include/smash/experiment.h`, `src/oscaroutput.cc`).

## 1. List modus configuration keys (`Modi: List:`)

| key | meaning (input_keys.h) |
|---|---|
| `File_Directory` | directory of the particle list; must exist (validator `std::filesystem::is_directory`) |
| `Filename` | one file that holds all events; mutually exclusive with `File_Prefix` |
| `File_Prefix`, `Shift_Id` | file name = prefix + running integer id, starting at `Shift_Id` (default 0); next file is opened when a file has no further event |
| `Optional_Quantities` | extra columns after the 10th column (default `["ID","charge"]`); allowed: ID, charge, ncoll, form_time, xsecfac, proc_type, time_last_coll, pdg_mother1, pdg_mother2, spin0..3, perturbative_weight |

`listmodus.cc` requires exactly one of the two (`"Either 'Filename' or 'File_Prefix' key must be used"`) and `param.n_ensembles > 1`
throws (`"ListModus only makes sense with one ensemble"`). The sampler format (`t x y z mass p0 px py pz pdg ID charge`) is exactly
the default column set, so no `Optional_Quantities` key is needed and extended columns are not required in the input. The `ID` column is
ignored by SMASH: IDs are re-assigned in the order of reading (header comment of the key).

A file is read event by event: lines of a block are collected until a line containing the string " end " (`next_event_`), so the
`# event k ensemble 0 out n` / `# event k ensemble 0 end 0 impact ...` layout of `spf_sample` is parsed as one event per block.
With `Filename`, SMASH processes `General: Nevents` blocks of the file in order; a request for more events than the file holds throws.

## 2. Particles with different times

`ListModus::initial_conditions` calls `backpropagate_to_same_time_if_needed_`. The listing in `listmodus.h` states that SMASH searches
for collisions at a common computational-frame time, so particles at different times are propagated backwards on straight lines to the
earliest time of the list (not to `Start_Time`; the start time is `earliest_formation_time`), and `propagation.cc`
(`backpropagate_straight_line`) does, for each particle, `set_formation_time(t)` (its original time) and
`set_cross_section_scaling_factor(0.0)`. Consequences for us: a particle with the time of its surface element is free-streamed back and
re-appears at that time with zero cross section until then; the evolution starts at the earliest time of the sampler list
(for the thermal part: `t_init`-ish; corona particles carry the OSCAR time of the initial state). `experiment.h` warns at the end if
`formation_time > end_time` (`"End time might be too small ... unformed particles"`), the afterburner checks this warning.
If all particles have the same time (sum of differences below `really_small`) nothing is changed.

## 3. Rule on particles at one position

`validate_list_of_particles_of_all_events_` reads the whole file in the constructor and throws `InvalidEvents`
(`"More than 2 particles with the same 4-position have been found in the same event"`) if more than two particles of an event have the
same (t, x, y, z) as a `std::to_string` key (6 decimals). Our sampler places particles with a uniform cell offset, so only the corona
list and element centroids with `position = none` could trigger it; the runner checks this before calling SMASH.

## 4. Mass and charge consistency

`try_create_particle` (listmodus.h doc): unknown PDG codes are skipped with a warning; if the mass differs from the SMASH pole mass, the
pole mass is used and the energy is recomputed from the momentum (`E^2 = p^2 + m^2`); stable particles are put on shell. The
sampler writes m = 0.940 (N) and 0.140 GeV (pi) while SMASH's `particles.txt` has N = 0.938 and pi = 0.138: the energy of each particle
changes by about 1 MeV and the total energy is therefore not conserved with respect to the file, only with respect to the
mass-shell-corrected list. The runner reports both (`E_on_smash_masses`). The charge column is only checked against the PDG code.

## 5. Decays and collisions switches (`Collision_Term`)

* `Force_Decays_At_End` (default true): all resonances decay after the last time step.
* `No_Collisions` (default false): "Disable all possible collisions, only allow decays" (the decays_only mode).
* `Ignore_Minimum_Decay_Width_For_Decays_At_The_End` (default false): if true, all non-strong decays of `decaymodes.txt` (weak and
  electromagnetic, also of pi0, eta, Sigma ...) are performed at the end. Default off, so pi0, eta, Sigma0 and Lambda stay.
* Potentials: `Potentials: Skyrme {Skyrme_A, Skyrme_B, Skyrme_Tau}`, `Symmetry {S_Pot}` need a `Lattice` block
  (`Origin`, `Sizes`, `Cell_Number`); the SMASH documentation example uses A = -209.2 MeV, B = 156.4 MeV, tau = 1.35.

## 6. Output used for provenance

`Output: Particles: Oscar2013, Only_Final: Yes, Extended: true` gives the final list (extended columns include `ncoll`, `form_time`,
`proc_type_origin`, `pdg_mother1`, `pdg_mother2`); `Output: Collisions: Oscar2013, Print_Start_End: true` gives the start list and every
interaction with `# interaction in n out m ... type T` followed by incoming and outgoing particles including their IDs; follow the IDs
from the start list (ID = row number of the input) through collisions and decays to label the final particles as
thermal / corona / mixed.

## 7. Running it

```
export SPF_SMASH=<smash build>/smash          # SMASH 3.4.2 executable (build recipe: tools/smash/BUILD.md)
spf_sample --surface <base> --out <dir> sampler.n_samples=10 ...                  # sampler output: <dir>/sampled.oscar + sampled.json
python3 tools/afterburner/spf_afterburner.py --sampler-dir <dir> --out <ab_dir> afterburner.mode=full
```

Keys (`config/defaults.json`, block `afterburner`; override as `afterburner.key=value`): `mode` full* / decays_only / off (S32); `end_time_fm` (> 0: absolute end time) or
`end_time_after_last_fm` = 80* (last formation time of the list + this value); `time_step_fm` 0.1; `potentials` none* / skyrme_symmetry (needs a 1 fm lattice, about 12 times slower);
`em_decays` off* / on; `provenance` true*; `jobs` (processes, 0 = cores - 1); `seed`; `cache_dir` (SMASH tabulation cache, Sect. 9; "" = `$SPF_SMASH_CACHE`, else `<out>/smash_tabulations`); `samples_per_process` (0* = all samples of the event in one SMASH process); `smash_particles_file` ("" = `<smash build>/../input/particles.txt`); `keep_smash_files`. Each sample is
one event of a SMASH run (List modus, `Filename`, `Nevents` = samples of the process (Sect. 9), `Only_Final`, extended particle output; collisions output with `Print_Start_End` for the provenance), the seed of sample k is `seed * 100003 + k`.
The runner takes the thermal / corona split from the sampler JSON (`thermal_range`; SMASH ids are the input row numbers, checked per sample) and stops with an error if SMASH is missing.

Cost: see Sect. 9 (start-up cache and batching; about 5.5 core-s per sample for `full` with K = 10 samples per process, 0.44 core-s for `decays_only`). `tools/afterburner/d1_job.sh` is the whole chain on the GPU node (build, fluid, sampling,
afterburner, tests); `test_afterburner.py` (A1 - A3), `analyse_d1.py` (A4), `recompute_A2.py`.

## 8. Output

`<ab_dir>/afterburner.oscar`: OSCAR2013, same 12 columns as the sampler file, one block per sample (`# event k ensemble 0 out n`), final particles (SMASH ids kept in the ID column; times and positions as written by SMASH at the end of the run; not post-processed). `afterburner.json`: per sample `input` / `final` (counts per PDG, N, E, Px, Py, Pz, B, Q),
`conservation` (dB, dQ, dE against the file and against the SMASH mass shell, dP), `interactions` (collisions, decays, collisions and decays later than last formation + dt, `mean_ncoll_final_particles`), `provenance`
(`n_thermal`, `n_corona`, `n_mixed`: final particles whose ancestors were all thermal / all corona / both), SMASH log counters, wall times. `afterburner_provenance.npz`: `origin_<k>` (0 thermal, 1 corona, 2 mixed, 3 unknown),
aligned with the rows of block k, and `id_<k>`, `time_inter_<k>`, `type_inter_<k>` (interaction times and SMASH process types). Mode `off` returns the input unchanged. Not kept: SMASH's full collision history (deleted unless `keep_smash_files`).
Limits: provenance is a statement about ancestry in SMASH's history (a final pion from a decay of a Delta that came from a thermal nucleon and a corona pion is `mixed`); with `full` 62 % of the final particles are `mixed`.

## 9. Start-up cost, tabulation cache and several samples per process (R1)

Measured with `tools/afterburner/bench_r1.py` (`docs/validation.md`, D1, R1). Two separate one-time costs per SMASH process were found:

1. **Resonance-integral tabulations: 43.2 s per process when the cache is cold, 0.37 - 0.42 s when it is warm.** SMASH computes the spectral-function integrals of its
   resonances at start-up (250 files, 1012 kB in total here) and can store them. `src/smash.cc`, command-line documentation: option `-t <dir>` / `--tabulations <dir>`
   "Overrides the path where tabulations are read from and written to"; "By default, the tabulations folder is created next to the output directory" - and the runner of the first
   version gave every sample its own output directory, so every sample recomputed them. `src/isoparticletype.cc` (`cache_integral`): the files are `<name>.bin`, they are re-used if the hash of the
   particle and decay-mode input and the SMASH version match (otherwise recomputed), and writing is protected by a file lock per tabulation, so several concurrent SMASH processes can share one directory
   (a process that finds the lock taken skips caching and computes the integral itself). The runner passes `-t <cache>`; the directory is `afterburner.cache_dir`, else the environment variable
   `SPF_SMASH_CACHE`, else `<out>/smash_tabulations`. Production jobs should set `SPF_SMASH_CACHE` once to a persistent directory and warm it with one run before starting many processes
   (otherwise processes that start together at an empty cache all compute the integrals).
2. **First collision event of a process: about 34 s, later events 0.65 - 1.35 s (mean 0.81 s).** In the SMASH log of a `full` process with 10 events (warm cache) the first event takes 34.2 s of computing time, events 1 - 9
   between 0.65 and 1.35 s each. The cost is absent in `decays_only` (first event 0.02 s). It is not removed by the tabulation cache and SMASH 3.4.2 has no option for it that I found; it is
   most likely work done at first use inside the collision finder (cross-section and resonance look-ups are filled on demand; I did not profile SMASH further, so the cause is not identified). It is paid once per process,
   so the number of samples per process is what matters.

Samples per process: the List modus reads one event after another from one file (`Filename`, `Nevents` = number of blocks; `listmodus.cc`, `next_event_` keeps the read position), the output
files then hold one block per event. The runner writes the K samples of an event as K blocks of one input file (`afterburner.samples_per_process` = 0: all in one process, n > 0: chunks of n; chunks run in parallel,
`afterburner.jobs`). Per-sample outputs stay separable: the k-th final block is the k-th sample, particle ids restart at 0 in every event (checked per sample by comparing the start list of the collisions
output with the input rows: 50 of 50 samples), and B, Q, E, P are checked per sample as before. Samples of one process share one random-number stream (seed `seed * 100003 + first sample of the chunk`) and a different
number of samples per process gives a different, equally valid, set of random numbers; results agree statistically with one process per sample (D1, R1). The end time is common to the events of a process (last
formation time of the event + 80 fm, as before).

Planning: wall time of a `full` process with K samples is about 34.6 s + 0.81 s (K - 1) on a free core, about 1.3 times that with 19 processes running on the 20-core node. Larger K amortises the fixed cost further: several fluid events can be run in one process by
concatenating their sampler lists into one input (not implemented; the runner takes one sampler directory); a projection (not measured) is 1.5 core-s per sample at K = 100.
