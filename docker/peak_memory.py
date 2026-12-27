#!/usr/bin/env python3
"""Run a Python script unchanged and append its peak GPU memory and time to a file.

usage: python3 peak_memory.py <output.jsonl> <script.py> [arguments]

On a GPU shared with other jobs set POOL_GB, e.g. 8: that much memory is taken at the start and
kept in the pool of PyTorch (empty_cache does nothing then), so another job cannot take it between
two frames. The computation and the peak of the allocated memory do not change.
"""
import json
import os
import runpy
import sys
import time

import torch


def keep_pool(size_gb):
    """Fill the memory pool of PyTorch and keep it for this process."""
    block = torch.empty(int(size_gb * 2**30), dtype=torch.uint8, device="cuda")
    del block
    torch.cuda.empty_cache = lambda: None
    torch.cuda.reset_peak_memory_stats()


def main():
    """Run the script as __main__ and write one JSON line."""
    out, script = sys.argv[1:3]
    sys.argv = sys.argv[2:]
    sys.path[0] = os.path.dirname(os.path.abspath(script))
    pool = float(os.environ.get("POOL_GB", "0"))
    if pool > 0:
        keep_pool(pool)
    start, status = time.time(), "error"
    try:
        runpy.run_path(script, run_name="__main__")
        status = "ok"
    except SystemExit as stop:
        status = "error" if stop.code else "ok"
        raise
    finally:
        line = {"script": script, "args": sys.argv[1:], "status": status,
                "seconds": round(time.time() - start, 1),
                "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                "pool_gb": pool, "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "torch": torch.__version__}
        with open(out, "a", encoding="utf-8") as log:
            log.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
