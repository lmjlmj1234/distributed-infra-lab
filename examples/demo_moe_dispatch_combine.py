#!/usr/bin/env python3
"""
Demo: MoE Dispatch & Combine

Shows the full token-routing lifecycle:
1. Router assigns top-2 experts to each token.
2. Dispatch sends token hidden states to the correct experts.
3. Each expert processes its assigned tokens (simulated).
4. Combine collects expert outputs and merges them back to original order.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from distributed_infra_lab.moe.router import simulate_gate_scores, topk_routing
from distributed_infra_lab.moe.dispatch import dispatch
from distributed_infra_lab.moe.combine import combine


def main():
    np.set_printoptions(precision=3, suppress=True)

    num_tokens = 6
    hidden_dim = 4
    num_experts = 4
    top_k = 2

    # Create random input tokens.
    rng = np.random.default_rng(123)
    tokens = rng.normal(loc=0, scale=0.5, size=(num_tokens, hidden_dim))

    print(f"Input tokens shape: {tokens.shape}")
    print(f"Tokens:\n{tokens}")

    # ── 1. Router ────────────────────────────────────────────────────────
    scores = simulate_gate_scores(num_tokens, num_experts, seed=42)
    routing = topk_routing(scores, top_k, verbose=True)

    # ── 2. Dispatch ──────────────────────────────────────────────────────
    dispatched = dispatch(tokens, routing, verbose=True)

    # ── 3. Expert computation (simulated) ────────────────────────────────
    # Each expert applies a *different* transformation to its tokens.
    # In production this is a full FFN (e.g. SwiGLU).
    # We use per-expert random matrices for illustration.
    print("\n" + "=" * 60)
    print("Expert Computation (simulated)")
    print("=" * 60)
    expert_outputs: dict[int, np.ndarray] = {}
    for e in range(num_experts):
        inp = dispatched.expert_inputs[e]
        if inp.shape[0] == 0:
            expert_outputs[e] = np.empty((0, hidden_dim), dtype=np.float32)
            print(f"  expert {e}: (no tokens)")
            continue
        # Simple per-expert linear transform (no bias).
        W = rng.normal(0, 0.5, size=(hidden_dim, hidden_dim))
        out = inp @ W
        expert_outputs[e] = out
        print(f"  expert {e} ({inp.shape[0]} tokens):")
        print(f"    input:\n{inp}")
        print(f"    output:\n{out}")

    # ── 4. Combine ───────────────────────────────────────────────────────
    combined = combine(dispatched, expert_outputs, verbose=True)

    # ── Verify ───────────────────────────────────────────────────────────
    assert combined.shape == (num_tokens, hidden_dim), \
        f"Expected ({num_tokens}, {hidden_dim}), got {combined.shape}"
    print("\n✓ MoE Dispatch + Combine correct — output shape matches.")


if __name__ == "__main__":
    main()
