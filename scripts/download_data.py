"""Download MedMNIST files from the official source, resuming interrupted downloads.

Every file is checked against MedMNIST's official MD5 checksum. Run again to continue.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import medmnist  # noqa: E402

from datasets.registry import ALL_DOMAINS, get_spec  # noqa: E402

CHUNK = 1 << 20


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(CHUNK * 16):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, part: Path) -> None:
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as err:
        if err.code == 416:  # Nothing left to download
            return
        raise
    with response:
        if response.status == 206:  # Content-Range: bytes 1000-1999/2000
            total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        else:  # Server ignored the range, so start this file again
            done, total = 0, int(response.headers.get("Content-Length", 0))
        shown = 0.0
        with open(part, "ab" if done else "wb") as f:
            while block := response.read(CHUNK):
                f.write(block)
                done += len(block)
                if time.time() - shown > 5:
                    shown = time.time()
                    print(f"  {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
    if total and done < total:
        raise OSError("connection closed early")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data/medmnist")
    p.add_argument("--size", type=int, default=224, choices=[28, 64, 128, 224])
    p.add_argument("--domains", nargs="+", default=ALL_DOMAINS)
    args = p.parse_args()
    root = Path(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.size == 28 else f"_{args.size}"

    for domain in args.domains:
        flag = get_spec(domain).medmnist_flag
        info = medmnist.INFO[flag]
        target = root / f"{flag}{suffix}.npz"
        part = target.with_name(target.name + ".part")
        expected = info[f"MD5{suffix}"]
        if target.exists() and md5(target) == expected:
            print(f"{target.name}: already complete")
            continue
        print(f"{target.name}: downloading", flush=True)
        for attempt in range(20):
            try:
                fetch(info[f"url{suffix}"], part)
                break
            except (OSError, http.client.HTTPException) as err:
                print(f"  interrupted ({err}); retrying", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
        else:
            raise SystemExit("Too many interruptions. Run the same command again to continue.")
        if md5(part) != expected:
            part.unlink()
            raise SystemExit(f"{target.name}: checksum mismatch, partial file removed. Run again.")
        os.replace(part, target)
        print(f"{target.name}: checksum OK", flush=True)
    print("ALL FILES READY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
