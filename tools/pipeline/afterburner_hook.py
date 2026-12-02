"""Afterburner hook of the dataset pipeline (WP10d). Interface for package D1 (tools/afterburner/), documented in docs/pipeline.md, Sect. 4.

run_afterburner(cfg, oscar_in, workdir, seed) -> (oscar_out_path, info)

  cfg["mode"] = "off"      pass-through: oscar_out = oscar_in, nothing is run, info = {"mode": "off"}.
  cfg["mode"] = anything else: the external runner given by cfg["command"] (a list; the placeholders {input}, {output}, {seed}, {config},
  {workdir} are replaced) is run. Contract of the runner:
    * input  : OSCAR2013 particle list (the sampler output: one event block per sample, the corona appended), columns t x y z mass p0 px py pz pdg ID charge;
    * output : OSCAR2013 particle list with the same columns and the same number of event blocks in the same order (the "# event N ensemble 0 out M"
               headers of the input are kept); the particles of block i are the final state of input block i;
    * IDs    : particles that exist in the input keep their ID; particles created by the afterburner (decay products, collision products) have IDs that
               do not occur in the input block. The pipeline marks them origin = 2 (afterburner-produced); the others keep the origin of the input
               (thermal or corona, decided from the sampler summary);
    * exit code 0 on success; the runner may write {output}.json (free-form summary stored in the unit log);
    * {seed}: 64-bit unsigned integer, different for every unit (derived by the pipeline from scenario seed, initial state, EoS, eps_sw).
  A non-zero exit code or a missing output marks the unit as failed (stage afterburner).
"""
import json
import os
import subprocess
import time


def run_afterburner(cfg, oscar_in, workdir, seed):
    mode = (cfg or {}).get("mode", "off")
    if mode == "off":
        return oscar_in, {"mode": "off", "seconds": 0.0}
    cmd = (cfg or {}).get("command")
    if not cmd:
        raise RuntimeError("afterburner.mode = %r needs afterburner.command (a list of arguments with {input} {output} {seed} {config} {workdir})" % mode)
    out = os.path.join(workdir, "afterburner_out.oscar")
    cfgfile = os.path.join(workdir, "afterburner_config.json")
    with open(cfgfile, "w") as f:
        json.dump({k: v for k, v in cfg.items() if k != "command"}, f, indent=1)
    sub = {"input": oscar_in, "output": out, "seed": str(int(seed)), "config": cfgfile, "workdir": workdir}
    argv = [str(a).format(**sub) for a in cmd]
    t0 = time.time()
    r = subprocess.run(argv, capture_output=True, text=True, cwd=cfg.get("cwd") or None)
    info = {"mode": mode, "seconds": time.time() - t0, "returncode": r.returncode}
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("afterburner failed (exit %d): %s" % (r.returncode, r.stderr[-400:]))
    if os.path.exists(out + ".json"):
        try:
            info["runner"] = json.load(open(out + ".json"))
        except Exception:
            pass
    return out, info
