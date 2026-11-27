#!/usr/bin/env python
"""Tiny Discord-webhook notifier (curl-based, stdlib only).

  python notify.py "message"
  python notify.py --file tables.md "message with attachment"

Webhook URL from $DISCORD_WEBHOOK_URL or ~/.galacto_webhook (one line).
Never raises — a failed ping must not kill a 10-hour job.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def webhook_url() -> str | None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if url:
        return url.strip()
    p = Path.home() / ".galacto_webhook"
    if p.exists():
        return p.read_text().strip()
    return None


def notify(message: str, file: str | None = None) -> bool:
    url = webhook_url()
    if not url:
        print("[notify] no webhook configured", file=sys.stderr)
        return False
    message = message[:1900]  # Discord hard limit is 2000 chars
    cmd = ["curl", "-sS", "-m", "20", "-o", "/dev/null"]
    if file:
        cmd += ["-F", "payload_json=" + json.dumps({"content": message}),
                "-F", f"file1=@{file}", url]
    else:
        cmd += ["-H", "Content-Type: application/json",
                "-d", json.dumps({"content": message}), url]
    try:
        subprocess.run(cmd, check=True, timeout=30)
        return True
    except Exception as e:  # noqa: BLE001 — best-effort by design
        print(f"[notify] failed: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--file", default=None)
    a = ap.parse_args()
    notify(a.message, a.file)
