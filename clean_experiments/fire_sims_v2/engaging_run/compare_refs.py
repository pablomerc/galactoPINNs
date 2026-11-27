"""Compare two --write-ref JSONs (e.g. GPU vs CPU) per probe epoch.
AGENT_loo_vs_chi.md step 2: must hold rel diff <~1e-4 at epochs 0/10/100;
500/1499 informational; stop only if an early probe disagrees by >1e-3.
usage: python compare_refs.py test.json ref.json"""
import json, sys
import numpy as np

test, ref = (json.load(open(p)) for p in sys.argv[1:3])
print(f"test {sys.argv[1]} ({test['backend']})  vs  ref {sys.argv[2]} ({ref['backend']})")
if test["input_sha256"] != ref["input_sha256"]:
    print("!! input sha256 differ")
worst_early = 0.0
for e in test["entries"]:
    r = next((x for x in ref["entries"] if x["n"] == e["n"] and x["trial"] == e["trial"]), None)
    if r is None:
        continue
    print(f"\nn={e['n']} trial={e['trial']}")
    print("  rule epochs: " + "  ".join(
        f"{k} {v}/{r['epochs'][k]}" + ("" if v == r["epochs"][k] else f" ({v - r['epochs'][k]:+d})")
        for k, v in e["epochs"].items()))
    print("  rel diff at probe epochs " + str(e["probe_epochs"]))
    for key in ("chi_fit", "gacc_b2", "flux_b2", "cv", "cvw"):
        a, b = np.asarray(e[key]), np.asarray(r[key])
        rd = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
        early = [d for ep, d in zip(e["probe_epochs"], rd) if ep <= 100]
        worst_early = max(worst_early, max(early))
        print(f"    {key:8s} " + "  ".join(f"{d:.1e}" for d in rd))
verdict = "PASS (<=1e-4)" if worst_early <= 1e-4 else ("OK-ish (<=1e-3)" if worst_early <= 1e-3 else "FAIL (>1e-3): stop")
print(f"\nworst early-probe (epochs <= 100) rel diff: {worst_early:.1e} -> {verdict}")
