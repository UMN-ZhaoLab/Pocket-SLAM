#!/usr/bin/env python3
"""Fetch EuRoC V2_01_easy in the ASL folder format (0.9 GB) and unpack it.

EuRoC (doi 10.3929/ethz-b-000690084) is published as one zip file per environment. This script
takes only the bytes of V2_01_easy.zip, with HTTP range requests, from a Hugging Face mirror of
the same file; size and CRC-32 come from the index of the archive. Standard library only.

usage: python3 fetch_euroc.py <euroc folder>        (safe to interrupt and run again)
"""
import pathlib
import sys
import time
import urllib.request
import zipfile
import zlib

URL = "https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset/resolve/main/vicon_room2.zip"
OFFSET, PACKED, SIZE, CRC = 2088951459, 882940281, 883081407, 0x53D8D375
SCENE = "V2_01_easy"
BLOCK = 16 << 20


def read_range(first, last):
    """Return the bytes first..last of the archive."""
    for attempt in range(20):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=60) as res:  # nosec B310 (https URL)
                body = res.read()
            if len(body) == last - first + 1:
                return body
        except OSError as err:
            print(f"  {err}, retrying", flush=True)
        time.sleep(3 * (attempt + 1))
    raise SystemExit("[fetch] the server kept failing; run the script again to resume")


def main():
    """Download, check and unpack the sequence."""
    root = pathlib.Path(sys.argv[1])
    target = root / SCENE
    if (target / "mav0/cam1/data").is_dir():
        print(f"[fetch] {target} is already there")
        return
    parts = root / f"{SCENE}.parts"
    parts.mkdir(parents=True, exist_ok=True)
    head = read_range(OFFSET, OFFSET + 29)
    start = OFFSET + 30 + int.from_bytes(head[26:28], "little") \
        + int.from_bytes(head[28:30], "little")
    paths = []
    for first in range(0, PACKED, BLOCK):
        path, size = parts / f"{first:012d}", min(BLOCK, PACKED - first)
        paths.append(path)
        if not path.exists() or path.stat().st_size != size:
            temp = path.with_suffix(".tmp")
            temp.write_bytes(read_range(start + first, start + first + size - 1))
            temp.rename(path)
    archive, crc, total = root / f"{SCENE}.zip", 0, 0
    inflater = zlib.decompressobj(-15)
    with open(archive, "wb") as out:
        for path in paths + [None]:
            data = inflater.decompress(path.read_bytes()) if path else inflater.flush()
            crc, total = zlib.crc32(data, crc), total + len(data)
            out.write(data)
    if (total, crc) != (SIZE, CRC):
        raise SystemExit(f"[fetch] wrong size or CRC; delete {parts} and try again")
    temp = root / f"{SCENE}.unpack"
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(temp, [n for n in packed.namelist() if n.startswith("mav0/")])
    temp.rename(target)
    archive.unlink()
    for path in paths:
        path.unlink()
    parts.rmdir()
    print(f"[fetch] {target}: {total / 1e6:.0f} MB, CRC-32 correct", flush=True)


if __name__ == "__main__":
    main()
