"""Benchmark sequential vs. multithreaded vectorized MCTS simulation throughput."""

from __future__ import annotations

import json
import time

from pvz_rl.mcts.mcts import MCTS
from pvz_rl.mcts.networks import PvZDualNet
from pvz_rl.sim.game import PvZEngine


def run_speedup_benchmark(searches: int = 12, sims_per_search: int = 96) -> dict:
    net = PvZDualNet(obs_dim=144, action_dim=316, hidden_dim=256, num_res_blocks=4)
    engines = [PvZEngine(difficulty=1, seed=100 + i) for i in range(searches)]
    for eng in engines:
        eng.state.sun = 400
        for _ in range(30):
            eng.step()

    seq_mcts = MCTS(net, num_simulations=sims_per_search, batch_size=1, num_workers=1)
    par_mcts = MCTS(net, num_simulations=sims_per_search, batch_size=16, num_workers=4)

    # Warmup
    seq_mcts.search(engines[0])
    par_mcts.search_parallel(engines[0])

    t0 = time.perf_counter()
    for eng in engines:
        seq_mcts.search(eng)
    seq_s = max(time.perf_counter() - t0, 1e-6)

    t1 = time.perf_counter()
    for eng in engines:
        par_mcts.search_parallel(eng)
    par_s = max(time.perf_counter() - t1, 1e-6)

    return {
        "searches": searches,
        "simulations_per_search": sims_per_search,
        "sequential_seconds": round(seq_s, 3),
        "parallel_batched_seconds": round(par_s, 3),
        "speedup_factor": round(seq_s / par_s, 2),
    }


if __name__ == "__main__":
    print(json.dumps(run_speedup_benchmark(), indent=2))
