import numpy as np, runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path("catalog_pilot.py")
cat, exact, y, s, d, z = g["cat"], g["exact"], g["y"], g["s"], g["d"], g["z"]
c = ((y - exact) / s) ** 2
o = np.argsort(-c)[:6]
for i in o:
    print(f"{cat[i]['name']:14s} src={cat[i]['src']} d={d[i]:.2f} z={z[i]:+.2f} y={y[i]:+.2f}+-{s[i]:.2f} model={exact[i]:+.2f} chi2={c[i]:.1f}")
print("chi2 total", c.sum(), "without top 3:", np.sort(c)[:-3].sum(), "N-3 =", len(c) - 3)
