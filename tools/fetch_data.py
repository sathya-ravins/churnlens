"""Download the public Telco churn CSV and check it against the pinned SHA-256."""

import hashlib
import sys
import urllib.request
from pathlib import Path

from churnlens.data import DEFAULT_RAW_PATH, RAW_SHA256, RAW_URL


def main() -> int:
    if DEFAULT_RAW_PATH.exists():
        print(f"{DEFAULT_RAW_PATH} already present")
        return 0
    # RAW_URL is a fixed https constant, never user input, so the file:// concern behind
    # Semgrep's dynamic-urllib-use-detected rule does not apply.
    with urllib.request.urlopen(RAW_URL, timeout=60) as response:  # nosemgrep
        body: bytes = response.read()
    digest = hashlib.sha256(body).hexdigest()
    if digest != RAW_SHA256:
        print(f"checksum mismatch: got {digest}, expected {RAW_SHA256}", file=sys.stderr)
        return 1
    DEFAULT_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    Path(DEFAULT_RAW_PATH).write_bytes(body)
    print(f"wrote {DEFAULT_RAW_PATH} ({len(body):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
