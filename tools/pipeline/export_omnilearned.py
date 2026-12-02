#!/usr/bin/env python3
"""Exporter from the pipeline HDF5 datasets to the OmniLearned custom-dataset layout (WP10d, decision S39).

  export_omnilearned.py CHUNK.h5 [CHUNK2.h5 ...] --out ROOT [--name custom] [--view all|detectable] [--label eos|eps_sw|eos_eps_sw]
                        [--max-particles M] [--eta rapidity|pseudorapidity] [--select-eps 4] [--select-eos table_two_phase]

Layout read by the fork (github.com/matplo/omnilearned-sbi, src/omnilearned/dataloader.py): ROOT/<name>/{train,val,test}/*.h5, each file with
  data    float32 (N, M, 5)  per particle [d_eta, d_phi, log pT, log E, species], zero padded; a particle is "present" when column 2 (log pT) != 0
  pid     float32 (N,)       event label (class of the classifier; here the EoS / switching-density class, see --label)
  global  float32 (N, G)     optional event features (--no-global to omit): n_particles, B_net, Q_net, n_p, n_pbar, n_n, n_pip, n_pim, n_Kp, n_Km
and the fork builds file_manifest.json / file_index.npy itself (omnilearned.dataloader.prepare_dataset); use --use-pid --pid-idx 4 --pid-dim 9 --dataset custom.
Features: d_eta is the rapidity y (or the pseudorapidity) in the collision frame, i.e. relative to the beam axis (there is no jet axis); d_phi is the
azimuth of the transverse momentum measured from the x axis of the frame. The reaction plane of a central event is not observable and the azimuth is
PERIODIC: phi = -pi and phi = +pi are the same direction. A network that takes d_phi as a plain number sees a spurious edge at +-pi; this is a
classifier-side issue (use sin/cos of d_phi or the periodic embedding of the model) and is not handled here nor in the fork.
Species table (column 4, integers; 0 is the padding value of the fork's embedding, pid_dim = 9):
  1 p, 2 pbar, 3 pi+, 4 pi-, 5 K+, 6 K-, 7 n, 8 other (pi0, nbar, K0, resonances, ...). The fork's default mapping (p, K -> pi; n -> 130) is not applied.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset as ds  # noqa: E402
import pipeline_common as pc  # noqa: E402

SPECIES_TABLE = {2212: 1, -2212: 2, 211: 3, -211: 4, 321: 5, -321: 6, 2112: 7}
OTHER = 8
PID_DIM = 9
SPECIES_NAMES = {0: "padding", 1: "p", 2: "pbar", 3: "pi+", 4: "pi-", 5: "K+", 6: "K-", 7: "n", 8: "other"}
GLOBAL_NAMES = ["n_particles", "B_net", "Q_net", "n_p", "n_pbar", "n_n", "n_pip", "n_pim", "n_Kp", "n_Km"]
LOGPT_FLOOR = 1e-6  # pT below this is set to it (log pT = 0 would mark padding), and log pT is never exactly 0


def species_ids(pdg):
    out = np.full(len(pdg), OTHER, dtype=np.float32)
    for code, k in SPECIES_TABLE.items():
        out[pdg == code] = k
    return out


def event_features(p, eta="rapidity"):
    """(n, 5) float32 array for the particles p (dict of arrays) of one event."""
    px, py, pz, E = (p[k].astype(np.float64) for k in ("px", "py", "pz", "E"))
    pt = np.maximum(np.hypot(px, py), LOGPT_FLOOR)
    if eta == "rapidity":
        d_eta = ds.rapidity(E, pz)
    else:
        pabs = np.sqrt(px * px + py * py + pz * pz)
        d_eta = 0.5 * np.log(np.maximum(pabs + pz, 1e-30) / np.maximum(pabs - pz, 1e-30))
    d_phi = np.arctan2(py, px)
    logpt = np.log(pt)
    logpt[np.abs(logpt) < 1e-9] = 1e-9
    logE = np.log(np.maximum(E, 1e-9))
    return np.stack([d_eta, d_phi, logpt, logE, species_ids(p["pdg"])], axis=1).astype(np.float32)


def labels_of(table, idx, mode, eos_order, eps_order):
    if mode == "eos":
        return np.array([eos_order.index(table["eos_label"][i]) for i in idx], dtype=np.float32)
    if mode == "eps_sw":
        return np.array([eps_order.index(round(float(table["eps_sw"][i]), 4)) for i in idx], dtype=np.float32)
    return np.array([eos_order.index(table["eos_label"][i]) * len(eps_order) + eps_order.index(round(float(table["eps_sw"][i]), 4)) for i in idx], dtype=np.float32)


def export(paths, root, name="custom", view="all", label="eos", max_particles=0, eta="rapidity", select_eps=None, select_eos=None, with_global=True, acceptance=None):
    import h5py
    sets = [ds.Dataset(p) for p in paths]
    eos_order = list(sets[0].attrs["scenario"]["eos"])
    eps_order = [round(float(x), 4) for x in sets[0].attrs["scenario"]["eps_sw"]]
    acc = acceptance or {}
    # first pass: view and the maximum multiplicity
    plans = []
    mmax = 0
    for d in sets:
        for sp in range(3):
            idx = d.select(split=pc.SPLIT_NAMES[sp], eos=select_eos, eps_sw=select_eps)
            if len(idx) == 0:
                continue
            plans.append((d, sp, idx))
            for i in idx:
                mmax = max(mmax, len(d.event(i, view, **acc)["px"]))
    M = max_particles or max(mmax, 1)
    written = {}
    for sp in range(3):
        os.makedirs(os.path.join(root, name, pc.SPLIT_NAMES[sp]), exist_ok=True)
    for d, sp, idx in plans:
        folder = os.path.join(root, name, pc.SPLIT_NAMES[sp])
        out = os.path.join(folder, os.path.splitext(os.path.basename(d.path))[0] + ".h5")
        X = np.zeros((len(idx), M, 5), dtype=np.float32)
        G = np.zeros((len(idx), len(GLOBAL_NAMES)), dtype=np.float32)
        trunc = 0
        for r, i in enumerate(idx):
            p = d.event(i, view, **acc)
            f = event_features(p, eta)
            # the M particles with the largest pT are kept when an event exceeds M (counted in the attribute truncated_events)
            if len(f) > M:
                keep = np.argsort(-f[:, 2])[:M]
                f = f[np.sort(keep)]
                trunc += 1
            X[r, :len(f)] = f
            pdg = p["pdg"]
            G[r] = [len(p["px"]), p["baryon"].sum(), p["charge"].sum()] + [int((pdg == c).sum()) for c in (2212, -2212, 2112, 211, -211, 321, -321)]
        y = labels_of(d.table, idx, label, eos_order, eps_order)
        with h5py.File(out, "w") as f:
            f.create_dataset("data", data=X, compression="gzip", compression_opts=4)
            f.create_dataset("pid", data=y)
            if with_global:
                f.create_dataset("global", data=G)
            f.attrs["source"] = os.path.basename(d.path)
            f.attrs["view"] = view
            f.attrs["label"] = label
            f.attrs["species_table"] = json.dumps({str(k): v for k, v in SPECIES_NAMES.items()})
            f.attrs["features"] = json.dumps(["d_eta", "d_phi", "log_pT", "log_E", "species"])
            f.attrs["global_features"] = json.dumps(GLOBAL_NAMES)
            f.attrs["eta"] = eta
            f.attrs["state_id"] = d.table["state_id"][idx].astype(np.int32)
            f.attrs["truncated_events"] = trunc
        written.setdefault(pc.SPLIT_NAMES[sp], []).append((out, len(idx)))
    meta = {"view": view, "label": label, "label_order": {"eos": eos_order, "eps_sw": eps_order}, "max_particles": M, "eta": eta, "species_table": SPECIES_NAMES,
            "files": {k: [list(x) for x in v] for k, v in written.items()}}
    with open(os.path.join(root, name, "export_info.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="custom")
    ap.add_argument("--view", default="all", choices=["all", "detectable"])
    ap.add_argument("--label", default="eos", choices=["eos", "eps_sw", "eos_eps_sw"])
    ap.add_argument("--max-particles", type=int, default=0)
    ap.add_argument("--eta", default="rapidity", choices=["rapidity", "pseudorapidity"])
    ap.add_argument("--select-eps", type=float, default=None)
    ap.add_argument("--select-eos", default=None)
    ap.add_argument("--no-global", action="store_true")
    a = ap.parse_args()
    m = export(a.files, a.out, a.name, a.view, a.label, a.max_particles, a.eta, a.select_eps, a.select_eos, not a.no_global)
    print(json.dumps({k: v for k, v in m.items() if k != "species_table"}, indent=1))


if __name__ == "__main__":
    main()
