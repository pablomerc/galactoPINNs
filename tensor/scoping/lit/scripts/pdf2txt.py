import sys
sys.path.insert(0, "/tmp/claude-239098/-orcd-pool-007-pablomer/15446e5b-91bc-4ada-856f-fa9c666bc23f/scratchpad/lit/pylib")
from pypdf import PdfReader
r = PdfReader(sys.argv[1])
with open(sys.argv[2], "w") as f:
    for i, p in enumerate(r.pages):
        f.write(f"\n=== PAGE {i+1} ===\n")
        try:
            f.write(p.extract_text() or "")
        except Exception as e:
            f.write(f"[extract error {e}]")
print(len(r.pages))
