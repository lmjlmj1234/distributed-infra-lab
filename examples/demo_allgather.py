#!/usr/bin/env python3
"""
Demo: All-Gather

Each rank starts with one chunk.  After all-gather, every rank holds all chunks.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from distributed_infra_lab.collectives.allgather import allgather


def main():
    W = 4
    N = 8
    chunk_len = N // W

    # Each rank starts with a chunk filled with (rank+1)
    chunks = [np.full(chunk_len, r + 1, dtype=np.float32) for r in range(W)]

    print("Initial chunks per rank:")
    for r in range(W):
        print(f"  rank {r} chunk[{r}]: {chunks[r]}")

    result = allgather(chunks, verbose=True)

    print("\n\nVerification:")
    expected = np.concatenate([np.full(chunk_len, r + 1, dtype=np.float32)
                                for r in range(W)])
    all_ok = True
    for r in range(W):
        ok = np.allclose(result[r], expected)
        all_ok = all_ok and ok
        print(f"  rank {r}: {result[r]}  {'✓' if ok else '✗'}")

    if all_ok:
        print("\n✓ All-Gather correct — every rank has the full tensor.")
    else:
        print("\n✗ Mismatch detected.")
        sys.exit(1)


if __name__ == "__main__":
    main()
