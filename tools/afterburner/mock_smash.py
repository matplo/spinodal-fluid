#!/usr/bin/env python3
"""Stand-in for the smash executable used only to test the runner plumbing without SMASH (not a physics model): copies the input events to
the final list unchanged and writes a collisions file in SMASH's layout. Usage as smash: mock_smash.py -i cfg.yaml -o outdir -f [-t dir]."""
import os, re, sys
a = sys.argv; cfg = open(a[a.index("-i") + 1]).read(); out = a[a.index("-o") + 1]
d = re.search(r'File_Directory: "(.*)"', cfg).group(1); fn = re.search(r'Filename: "(.*)"', cfg).group(1); nev = int(re.search(r"Nevents: (\d+)", cfg).group(1))
if "-t" in a: os.makedirs(a[a.index("-t") + 1], exist_ok=True)
os.makedirs(out, exist_ok=True)
ev, cur = [], None
for ln in open(os.path.join(d, fn)):
    if ln.startswith("# event") and " out " in ln: cur = []
    elif ln.startswith("# event") and " end " in ln: ev.append(cur); cur = None
    elif cur is not None and not ln.startswith("#"): cur.append(ln.split())
assert len(ev) >= nev
with open(os.path.join(out, "particle_lists.oscar"), "w") as p, open(os.path.join(out, "full_event_history.oscar"), "w") as h:
    for f in (p, h): f.write("#!OSCAR2013 x\n# Units\n# mock\n")
    for k in range(nev):
        rows = [r[:10] + [str(i), r[11]] for i, r in enumerate(ev[k])]
        h.write(f"# event {k} ensemble 0 in {len(rows)}\n" + "".join(" ".join(r) + "\n" for r in rows))
        # one decay of the last particle into a copy with a new id
        if rows:
            last = rows[-1]; new = last[:10] + [str(len(rows)), last[11]]
            h.write("# interaction in 1 out 1 rho 0 weight 0 partial 0 type 5\n" + " ".join(last) + "\n" + " ".join(new) + "\n")
            fin = rows[:-1] + [new]
        else: fin = rows
        for f in (p, h): f.write(f"# event {k} ensemble 0 out {len(fin)}\n" + "".join(" ".join(r) + "\n" for r in fin))
        p.write(f"# event {k} ensemble 0 end 0 impact   0.000 scattering_projectile_target yes\n")
        h.write(f"# event {k} ensemble 0 end 0 impact   0.000 scattering_projectile_target yes\n")
print("[0'0'0]  INFO      Experiment     :   10.481     612.070       0.000      612.070     1.104819      0.000000              0        554    1.5 [s]")
