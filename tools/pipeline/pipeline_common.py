"""Shared helpers of the dataset pipeline (WP10d): seeds, OSCAR2013 reader, species rules, split rule. numpy only."""
import hashlib
import json
import math
import os
import re

import numpy as np

M64 = (1 << 64) - 1


# ----------------------------------------------------------------------------------------------- seeds (decision S38)
def splitmix64(s):
    """One splitmix64 step on the state s; returns (new_state, output). Same function as include/spf/particlisation/rng.hpp."""
    s = (s + 0x9E3779B97F4A7C15) & M64
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return s, z ^ (z >> 31)


def derive_seed(base, event_id, sample_id):
    """Mirror of spf::particlisation::derive_seed: the seed of sample `sample_id` of event `event_id` for the base seed `base`."""
    s, a = splitmix64(base & M64)
    s = a ^ ((event_id + 0x632BE59BD9B4E019) & M64)
    s, b = splitmix64(s)
    s = b ^ ((sample_id + 0x9E3779B185EBCA87) & M64)
    return splitmix64(s)[1]


def h64(text):
    """First 8 bytes of sha256(text) as an unsigned integer."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def config_seed(scenario_seed, eos_label, eps_sw):
    """Base sampler seed (sampler.seed) of one configuration (EoS label, eps_sw in units of eps_s).

    base = splitmix chain over (scenario seed, sha256-64 of the EoS label, round(1000 eps_sw)); the sampler then derives the seed of every sample
    from (base, initial-state id = event id, sample index) with derive_seed. The seed of one sample is therefore a pure function of
    (scenario seed, initial-state id, EoS label, eps_sw, sample index): reproducible, and different for every configuration."""
    s, a = splitmix64(int(scenario_seed) & M64)
    s = a ^ h64("eos:" + eos_label)
    s, b = splitmix64(s)
    s = b ^ (int(round(1000 * float(eps_sw))) + 0x2545F4914F6CDD1D)
    return splitmix64(s & M64)[1] & 0x7FFFFFFFFFFFFFFF  # sampler.seed is read as a signed 64-bit integer


def sample_seed(scenario_seed, state_id, eos_label, eps_sw, sample_index):
    return derive_seed(config_seed(scenario_seed, eos_label, eps_sw), state_id, sample_index)


# ----------------------------------------------------------------------------------------------- split rule (decision S39)
def split_of_state(state_id, fractions=(0.7, 0.15, 0.15), seed=1):
    """0 = train, 1 = val, 2 = test from a hash of (seed, initial-state id): independent of the other states and of the chunking."""
    u = h64("split:%d:%d" % (seed, state_id)) / float(1 << 64)
    return 0 if u < fractions[0] else (1 if u < fractions[0] + fractions[1] else 2)


def split_rank(state_ids, fractions=(0.7, 0.15, 0.15), seed=1):
    """Quota rule over a fixed list of states: states are ordered by the hash and cut at round(cumulative fraction * n). Returns {id: split}.
    With n >= 3 every split gets at least one state. Changing the list changes the assignment."""
    ids = sorted(set(int(i) for i in state_ids), key=lambda i: h64("split:%d:%d" % (seed, i)))
    n = len(ids)
    cuts = [int(round(n * fractions[0])), int(round(n * (fractions[0] + fractions[1])))]
    if n >= 3:
        cuts[0] = max(1, min(cuts[0], n - 2))
        cuts[1] = max(cuts[0] + 1, min(cuts[1], n - 1))
    return {i: (0 if k < cuts[0] else (1 if k < cuts[1] else 2)) for k, i in enumerate(ids)}


SPLIT_NAMES = ["train", "val", "test"]


# ----------------------------------------------------------------------------------------------- species rules
def baryon_number(pdg):
    """Baryon number from the PDG code: hadrons with |pdg| >= 1000 are baryons (sign of the code), nuclei 10LZZZAAAI carry A, mesons 0."""
    a = abs(int(pdg))
    if a >= 1000000000:
        return int(math.copysign((a // 10) % 1000, pdg))
    if a >= 1000:
        return 1 if pdg > 0 else -1
    return 0


baryon_number_vec = np.vectorize(baryon_number, otypes=[np.int32])

# multiplicity columns of the event table: name -> PDG
MULT_PDG = {"n_p": 2212, "n_pbar": -2212, "n_n": 2112, "n_nbar": -2112, "n_pip": 211, "n_pim": -211, "n_pi0": 111, "n_Kp": 321, "n_Km": -321}

ORIGIN_THERMAL, ORIGIN_CORONA, ORIGIN_AFTERBURNER = 0, 1, 2


# ----------------------------------------------------------------------------------------------- OSCAR2013 reader
def read_oscar_events(path):
    """Reads an OSCAR2013 particle list (output blocks only). Returns a list of dicts {event, ensemble, n, impact, cols: {name: ndarray}}
    in file order; the columns are those of the header line (t x y z mass p0 px py pz pdg ID charge, lower case)."""
    events, cur, rows = [], None, []
    names = None
    with open(path) as f:
        for line in f:
            if line.startswith("#!OSCAR2013"):
                names = [w.lower() for w in line.split()[2:]]
                continue
            if line.startswith("#"):
                w = line.split()
                if len(w) >= 6 and w[1] == "event" and w[3] == "ensemble":
                    if w[5] == "out":
                        cur = {"event": int(w[2]), "ensemble": int(w[4]), "n": int(w[6]), "impact": float("nan")}
                        rows = []
                    elif w[5] == "end" and cur is not None:
                        if "impact" in w:
                            cur["impact"] = float(w[w.index("impact") + 1])
                        arr = np.array([r.split() for r in rows], dtype=np.float64).reshape(len(rows), len(names))
                        cur["cols"] = {nm: arr[:, k] for k, nm in enumerate(names)}
                        if len(rows) != cur["n"]:
                            raise ValueError("%s: event %d announces %d particles, %d found" % (path, cur["event"], cur["n"], len(rows)))
                        events.append(cur)
                        cur = None
                continue
            if cur is not None and line.strip():
                rows.append(line)
    return events


def oscar_event_impacts(path):
    """{event number: impact parameter} from the end lines of an OSCAR2013 file."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.startswith("# event") and " end " in line and "impact" in line:
                w = line.split()
                out[int(w[2])] = float(w[w.index("impact") + 1])
    return out


def oscar_event_numbers(path):
    """Event numbers of the output blocks, in file order."""
    ev = []
    with open(path) as f:
        for line in f:
            if line.startswith("# event") and " out " in line:
                n = int(line.split()[2])
                if n not in ev:
                    ev.append(n)
    return ev


def file_sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def load_scenario(path):
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore
        except ImportError as e:
            raise RuntimeError("YAML scenario files require PyYAML (pip install pyyaml)") from e
        return yaml.safe_load(text)
    return json.loads(text)


# ----------------------------------------------------------------------------------------------- EoS entries (scenario key "eos")
LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")
SAMPLER_TABLE_KEYS = {"model", "label", "sampler_thermo_table"}


def _short(name):
    """'table_crossover' -> 'crossover'; a path -> its file name without extension."""
    base = os.path.basename(str(name).rstrip("/"))
    for ext in (".json", ".bin"):
        if base.endswith(ext):
            base = base[:-len(ext)]
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", base[6:] if base.startswith("table_") else base)


def normalize_eos(eos):
    """Scenario key "eos" -> list of entries {label, model, sampler_thermo_table} (sampler_thermo_table "" = the sampler uses the fluid's table).

    An entry is a string (label = EoS model name, as before) or a dict {"model": ..., "sampler_thermo_table": ..., "label": ...}: "model" is the fluid EoS
    (key eos.model; scenario "eos_models" may still map a label to other key=value overrides), "sampler_thermo_table" the EoS whose table the sampler uses
    for T and mu_B of every surface element (sampler.thermo_table_path; an EoS model name table_two_phase | table_maxwell | table_crossover, resolved
    through eos.table_path_<model> like the fluid's tables, or a table stem / .json path, environment variables expanded) and "label" the unique name of
    the combination (default: the model, or <model>_Ts_<table> with a sampling table). Labels are used in unit names, seeds and the dataset."""
    entries, seen = [], set()
    for e in eos:
        if isinstance(e, str):
            d = {"model": e}
        elif isinstance(e, dict):
            bad = set(e) - SAMPLER_TABLE_KEYS
            if bad or "model" not in e:
                raise ValueError("eos entry %r: keys must be model (required), sampler_thermo_table, label (unknown: %s)" % (e, sorted(bad)))
            d = dict(e)
        else:
            raise ValueError("eos entry %r is neither a string nor an object" % (e,))
        tab = d.get("sampler_thermo_table") or ""
        if not isinstance(tab, str) or not isinstance(d["model"], str) or not d["model"]:
            raise ValueError("eos entry %r: model and sampler_thermo_table must be strings" % (e,))
        label = d.get("label") or (d["model"] if not tab else "%s_Ts_%s" % (d["model"], _short(tab)))
        if not LABEL_RE.match(label):
            raise ValueError("eos label %r: use letters, digits, '_', '.', '-' (the label is part of unit and file names)" % label)
        if label in seen:
            raise ValueError("duplicate eos label %r: every combination needs its own label" % label)
        seen.add(label)
        entries.append({"label": label, "model": d["model"], "sampler_thermo_table": tab})
    if not entries:
        raise ValueError("scenario has no eos entries")
    return entries


def normalize_scenario(scen):
    """Copy of the scenario with "eos" = the list of labels (what readers of the dataset's scenario attribute expect) and "eos_entries" = the full entries."""
    s = dict(scen)
    entries = normalize_eos(scen["eos"])
    s["eos_entries"] = entries
    s["eos"] = [e["label"] for e in entries]
    return s


def eps_tag(eps):
    return ("%g" % float(eps)).replace(".", "p")
