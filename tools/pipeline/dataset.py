"""HDF5 dataset of final-state point clouds (WP10d, decision S39).

File layout (schema_version 1), one file per chunk of initial states, built from per-unit files with the same layout:
  /particles/{px,py,pz,E,mass}   float32 [Np]   (concatenated over events, GeV)
  /particles/{pdg,charge,baryon,origin}  int32 [Np]   origin: 0 thermal, 1 corona, 2 produced by the afterburner
  /events/offset int64, n_particles int32        event i owns particles[offset[i] : offset[i] + n_particles[i]]
  /events/<column>  [Ne]                          the event table, see EVENT_COLUMNS
  /events/eos_label  vlen utf-8 string [Ne]
  /configs/<eos_label>_sw<eps>   group with attributes config_used (JSON), eos_table_sha256, code_version, backend, sampler_seed_base, ...
  attributes of the root: schema, schema_version, scenario (JSON), afterburner (JSON), acceptance (JSON), created
Views ("all", "detectable") are computed at read time by Dataset.event(...): "detectable" drops neutrons, antineutrons and pi0 and applies
the acceptance |y| <= y_max and pt_min <= pT <= pt_max (rapidity y from E and pz, in the frame of the file = the collision frame).
"""
import datetime
import json
import os

import h5py
import numpy as np

from pipeline_common import SPLIT_NAMES

SCHEMA = "spf_pipeline_dataset"
SCHEMA_VERSION = 1

PARTICLE_FLOATS = ["px", "py", "pz", "E", "mass"]
PARTICLE_INTS = ["pdg", "charge", "baryon", "origin"]
# name: dtype of the numeric columns of the event table (eos_label is a string column)
EVENT_COLUMNS = {
    "state_id": "i4", "eos_id": "i4", "eps_sw": "f4", "e_lab_gev": "f4", "impact_fm": "f4", "sample": "i4", "seed": "u8",
    "split": "i1", "surface_closed": "i1",
    "n_total": "i4", "n_thermal": "i4", "n_corona": "i4", "n_afterburner": "i4",
    "n_p": "i4", "n_pbar": "i4", "n_n": "i4", "n_nbar": "i4", "n_pip": "i4", "n_pim": "i4", "n_pi0": "i4", "n_Kp": "i4", "n_Km": "i4",
    "B_net": "i4", "Q_net": "i4",
    "truth_mom5_max": "f8", "truth_mom7_max": "f8", "truth_enh5": "f8", "truth_enh7": "f8",
    "truth_clumps_max": "i4", "truth_clumps_end": "i4", "truth_t_end_fm": "f8", "truth_t_fluid_end_fm": "f8",
}
DEFAULT_ACCEPTANCE = {"y_max": 1.0, "pt_min": 0.05, "pt_max": 3.0, "drop_pdg": [2112, -2112, 111]}


def _maybe_json(v):
    """Attributes that are dict or list were stored as JSON text: decode those, leave other strings (also empty ones) alone."""
    if isinstance(v, str) and v[:1] in ("{", "["):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def _str_dtype():
    return h5py.string_dtype("utf-8")


def write_events(path, events, configs, attrs, tmp_suffix=".tmp"):
    """Writes a dataset file atomically (temporary name, then rename).

    events: list of dicts with the keys of EVENT_COLUMNS, 'eos_label', 'unit' (string) and 'particles' = dict of equally long arrays (PARTICLE_FLOATS +
    PARTICLE_INTS). configs: {name: dict of attributes}. attrs: root attributes (dict; dict values are stored as JSON)."""
    n_ev = len(events)
    cols = {k: np.zeros(n_ev, dtype=t) for k, t in EVENT_COLUMNS.items()}
    labels, units = [], []
    n_part = np.array([len(e["particles"]["px"]) for e in events], dtype=np.int32)
    offset = np.zeros(n_ev, dtype=np.int64)
    if n_ev:
        offset[1:] = np.cumsum(n_part[:-1])
    for i, e in enumerate(events):
        for k in EVENT_COLUMNS:
            cols[k][i] = e[k]
        labels.append(e["eos_label"])
        units.append(e["unit"])
    tmp = path + tmp_suffix
    with h5py.File(tmp, "w") as f:
        f.attrs["schema"] = SCHEMA
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["created_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
        g = f.create_group("particles")
        for k in PARTICLE_FLOATS:
            g.create_dataset(k, data=(np.concatenate([e["particles"][k] for e in events]) if n_ev else np.zeros(0)).astype(np.float32), compression="gzip", compression_opts=4, shuffle=True)
        for k in PARTICLE_INTS:
            g.create_dataset(k, data=(np.concatenate([e["particles"][k] for e in events]) if n_ev else np.zeros(0)).astype(np.int32), compression="gzip", compression_opts=4, shuffle=True)
        ge = f.create_group("events")
        ge.create_dataset("offset", data=offset)
        ge.create_dataset("n_particles", data=n_part)
        for k, v in cols.items():
            ge.create_dataset(k, data=v)
        ge.create_dataset("eos_label", data=np.array(labels, dtype=object), dtype=_str_dtype())
        ge.create_dataset("unit", data=np.array(units, dtype=object), dtype=_str_dtype())
        gc = f.create_group("configs")
        for name, a in configs.items():
            c = gc.create_group(name)
            for k, v in a.items():
                c.attrs[k] = json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
        f.attrs["complete"] = 1
    os.replace(tmp, path)


def merge_files(paths, out_path):
    """Concatenates dataset files (unit files or chunks) into one file. The events keep the order of `paths`; configs are united."""
    events, configs, attrs = [], {}, None
    for p in paths:
        with h5py.File(p, "r") as f:
            if attrs is None:
                attrs = {k: (json.loads(v) if k in ("scenario", "afterburner", "acceptance") and isinstance(v, str) else v) for k, v in f.attrs.items()
                         if k not in ("complete", "created_utc", "schema", "schema_version")}
            for name, g in f["configs"].items():
                configs[name] = {k: _maybe_json(v) for k, v in g.attrs.items()}
        events.extend(Dataset(p).all_events_raw())
    write_events(out_path, events, configs, attrs or {})


class Dataset:
    """Read access to one dataset file."""

    def __init__(self, path):
        self.path = path
        with h5py.File(path, "r") as f:
            if f.attrs.get("schema") != SCHEMA:
                raise ValueError("%s is not a %s file" % (path, SCHEMA))
            if int(f.attrs["schema_version"]) != SCHEMA_VERSION:
                raise ValueError("unsupported schema_version %s" % f.attrs["schema_version"])
            self.attrs = {k: (json.loads(v) if k in ("scenario", "afterburner", "acceptance") and isinstance(v, str) else v) for k, v in f.attrs.items()}
            self.table = {k: f["events"][k][()] for k in list(EVENT_COLUMNS) + ["offset", "n_particles"]}
            self.table["eos_label"] = np.array([s.decode() if isinstance(s, bytes) else s for s in f["events"]["eos_label"][()]], dtype=object)
            self.table["unit"] = np.array([s.decode() if isinstance(s, bytes) else s for s in f["events"]["unit"][()]], dtype=object)
            self.configs = {n: {k: v for k, v in g.attrs.items()} for n, g in f["configs"].items()}
        self.n_events = len(self.table["offset"])
        self._f = None

    def _file(self):
        if self._f is None:
            self._f = h5py.File(self.path, "r")
        return self._f

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def __len__(self):
        return self.n_events

    def eos_entries(self):
        """Entries {label, model, sampler_thermo_table} of the scenario (older files: labels only, model = label, no sampler table)."""
        sc = self.attrs.get("scenario") or {}
        if sc.get("eos_entries"):
            return list(sc["eos_entries"])
        return [{"label": e, "model": e, "sampler_thermo_table": ""} for e in sc.get("eos", [])]

    def acceptance(self, **over):
        a = dict(DEFAULT_ACCEPTANCE)
        a.update(self.attrs.get("acceptance") or {})
        a.update(over)
        return a

    def select(self, split=None, eos=None, eps_sw=None, state_ids=None):
        """Indices of the events with the given split name (train/val/test), EoS label, eps_sw and/or initial-state ids."""
        m = np.ones(self.n_events, dtype=bool)
        if split is not None:
            m &= self.table["split"] == SPLIT_NAMES.index(split)
        if eos is not None:
            m &= self.table["eos_label"] == eos
        if eps_sw is not None:
            m &= np.isclose(self.table["eps_sw"], eps_sw)
        if state_ids is not None:
            m &= np.isin(self.table["state_id"], list(state_ids))
        return np.nonzero(m)[0]

    def _raw(self, i):
        f = self._file()
        a, n = int(self.table["offset"][i]), int(self.table["n_particles"][i])
        return {k: f["particles"][k][a:a + n] for k in PARTICLE_FLOATS + PARTICLE_INTS}

    def all_events_raw(self):
        """Events as the dictionaries accepted by write_events (used by merge_files)."""
        out = []
        for i in range(self.n_events):
            e = {k: self.table[k][i] for k in EVENT_COLUMNS}
            e["eos_label"], e["unit"] = self.table["eos_label"][i], self.table["unit"][i]
            e["particles"] = self._raw(i)
            out.append(e)
        return out

    def event(self, i, view="all", **acceptance):
        """Particles of event i as a dict of arrays. view = 'all' | 'detectable'."""
        p = self._raw(i)
        if view == "all":
            return p
        if view != "detectable":
            raise ValueError("view must be 'all' or 'detectable'")
        a = self.acceptance(**acceptance)
        return {k: v[detectable_mask(p, a)] for k, v in p.items()}

    def counts(self, view="all", **acceptance):
        """Multiplicity of every event in the given view."""
        return np.array([len(self.event(i, view, **acceptance)["px"]) for i in range(self.n_events)], dtype=np.int64)


def rapidity(E, pz):
    E = np.asarray(E, dtype=np.float64)
    pz = np.asarray(pz, dtype=np.float64)
    return 0.5 * np.log(np.maximum(E + pz, 1e-30) / np.maximum(E - pz, 1e-30))


def detectable_mask(p, acc):
    """Mask of the particles of the 'detectable' view: no particle of acc['drop_pdg'] (neutrons, antineutrons, pi0) and the acceptance cut."""
    pt = np.hypot(p["px"].astype(np.float64), p["py"].astype(np.float64))
    y = rapidity(p["E"], p["pz"])
    m = ~np.isin(p["pdg"], acc["drop_pdg"])
    m &= np.abs(y) <= acc["y_max"]
    m &= (pt >= acc["pt_min"]) & (pt <= acc["pt_max"])
    return m
