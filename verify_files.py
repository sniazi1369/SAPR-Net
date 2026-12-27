# Copyright © 2026 Saeed Mohammadnejad Niazi and Mahdi Hasanlou.
# All rights reserved except as granted in LICENSE. See NOTICE.md.

"""Check the supplied SHA-256 manifest without executing or changing the model."""

import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    records = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not records:
        raise SystemExit("Empty checksum manifest.")
    failures = []
    for line in records:
        digest, name = line.split("  ", 1)
        file = (root / name).resolve()
        if root not in file.parents or not file.is_file():
            failures.append(name)
            continue
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            failures.append(name)
    if failures:
        raise SystemExit("Missing or modified files\n" + "\n".join(failures))
    print(f"SHA-256 verified for {len(records)} release files.")


if __name__ == "__main__":
    main()
