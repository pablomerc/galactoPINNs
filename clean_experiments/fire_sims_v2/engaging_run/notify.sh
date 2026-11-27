#!/usr/bin/env bash
# usage: notify.sh "message" — posts to the Discord webhook in ~/.galacto_webhook
# (JSON-escaped by python, so quotes/newlines in the message are safe).
/orcd/pool/007/pablomer/galactoPINNs/.venv/bin/python - "$*" <<'PY' || true
import json, sys, urllib.request, pathlib
url = (pathlib.Path.home() / ".galacto_webhook").read_text().strip()
body = json.dumps({"content": sys.argv[1][:1900]}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json",
                                                      "User-Agent": "curl/8.0"})
urllib.request.urlopen(req, timeout=20)
PY
