"""Offline verification & paired bootstrap 95% CI over committed eval/results/runs.csv.

Recomputes the 356 deduplicated evaluation runs across all five batches (full, v2, v3,
hard2, subforce) using Python stdlib only, with zero network calls.
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean

CSV_PATH = Path(__file__).resolve().parent / "results" / "runs.csv"


def paired_bootstrap_ci(deltas: list[float], n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(deltas)
    samples = sorted(mean(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def main() -> None:
    with CSV_PATH.open(encoding="utf-8") as stream:
        raw_rows = list(csv.DictReader(stream))

    last = {(r["batch"], r["task"], r["strategy"]): r for r in raw_rows}
    assert len(raw_rows) == 376 and len(last) == 356, f"Unexpected counts: raw={len(raw_rows)} dedup={len(last)}"

    counts = Counter(r["batch"] for r in last.values())
    assert counts == Counter({"full": 120, "v2": 120, "v3": 60, "hard2": 40, "subforce": 16}), counts
    print("Verified batch counts (356 runs):", dict(counts))

    hard = [r for r in last.values() if r["batch"] == "hard2"]
    by_strat = {}
    for strat in ("baseline", "summarize", "spill", "spill_append"):
        group = {r["task"]: r for r in hard if r["strategy"] == strat}
        assert set(group) == {f"h{i:02}" for i in range(1, 11)}, strat
        by_strat[strat] = group

    tasks = sorted(by_strat["baseline"])
    base_cost = mean(float(by_strat["baseline"][t]["estimated_CNY"]) for t in tasks)
    base_peak = mean(int(by_strat["baseline"][t]["peak_tokens"]) for t in tasks)
    base_steps = mean(int(by_strat["baseline"][t]["steps"]) for t in tasks)

    print("\nHard suite (10 tasks x 4 strategies, trigger=8k, paired bootstrap 5,000 resamples):")
    print(f"{'strategy':14s} {'solved':>7s} {'cost(CNY)':>10s} {'ratio':>7s} {'cost Δ 95% CI':>22s} {'peak':>8s} {'peak Δ':>8s} {'steps':>6s}")
    for strat in ("baseline", "summarize", "spill", "spill_append"):
        g = by_strat[strat]
        solved = sum(int(g[t]["solved"]) for t in tasks)
        cost = mean(float(g[t]["estimated_CNY"]) for t in tasks)
        peak = mean(int(g[t]["peak_tokens"]) for t in tasks)
        steps = mean(int(g[t]["steps"]) for t in tasks)
        if strat == "baseline":
            ci_str = "baseline"
        else:
            deltas = [float(g[t]["estimated_CNY"]) - float(by_strat["baseline"][t]["estimated_CNY"]) for t in tasks]
            lo, hi = paired_bootstrap_ci(deltas)
            ci_str = f"[{lo:+.4f}, {hi:+.4f}]"
        print(f"{strat:14s} {solved:>4d}/10 {cost:>10.4f} {cost / base_cost:>6.2f}x {ci_str:>22s} {peak:>8.0f} {peak / base_peak - 1:>+7.1%} {steps:>6.1f}")

    # Assert headline README numbers match raw data within rounding tolerance
    assert abs(base_cost - 0.1217) < 0.0002
    assert abs(base_peak - 29661) < 2
    assert abs(base_steps - 28.1) < 0.1
    assert sum(int(by_strat["baseline"][t]["solved"]) for t in tasks) == 8
    assert sum(int(by_strat["summarize"][t]["solved"]) for t in tasks) == 4
    assert sum(int(by_strat["spill"][t]["solved"]) for t in tasks) == 6
    assert sum(int(by_strat["spill_append"][t]["solved"]) for t in tasks) == 6
    print("\nALL_EVAL_NUMBERS_VERIFIED")


if __name__ == "__main__":
    main()
