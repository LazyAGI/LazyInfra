"""Small CPU experiments for Appendix A. Uses only the Python standard library."""

import argparse
from statistics import mean


def update():
    # For the loss (w - label)**2 / 2, one label contributes w - label.
    weight, learning_rate = 0.0, 0.1
    for name, groups, expected in (
        ("baseline", ([2], [0, 0, 0]), -0.5),
        ("regroup", ([2, 0], [0, 0]), -0.5),
        ("mask", ([2], []), -2.0),
    ):
        gradients = [[weight - label for label in group] for group in groups]
        gradient = sum(map(sum, gradients)) / sum(map(len, groups))
        next_weight = weight - learning_rate * gradient
        assert gradient == expected
        print(f"{name}: gradient={gradient:g}, weight={next_weight:g}")
        if name == "baseline":
            rank_mean = mean(mean(group) for group in gradients)
            assert rank_mean == -1
            print(f"equal ranks: gradient={rank_mean:g}, weight={weight - learning_rate * rank_mean:g}")


def timing():
    steps, tokens_per_step = 20, 65_536
    base, candidate, repeat = 10.00, 9.60, 10.04  # Synthetic elapsed seconds.
    for name, seconds in (("A", base), ("B", candidate), ("A-repeat", repeat)):
        print(f"{name}: {1000 * seconds / steps:.0f} ms/step, "
              f"{steps * tokens_per_step / seconds:.0f} tokens/s")
    print(f"step time saved: {1 - candidate / base:.2%}")
    print(f"throughput gained: {base / candidate - 1:.2%}")
    for communication in (10, 40):
        # Both branches start at zero. The consumer waits for both.
        before = max(30, communication)
        after = max(0, communication)
        print(f"communication={communication} ms: consumer ready {before} -> {after} ms")


def tools():
    # Replay two tool replies in reverse arrival order; match them by call ID.
    replies = [("call-B", [(3, 5), (5, 6)]), ("call-A", [(2, 6), (4, 6)])]
    by_id = dict(replies)
    print(f"arrival order: {', '.join(call_id for call_id, _ in replies)}")
    for call_id, expected in (("call-A", (12, 36)), ("call-B", (11, 45))):
        rows = by_id[call_id]
        count = sum(frequency for _, frequency in rows)
        total = sum(value * frequency for value, frequency in rows)
        assert (count, total) == expected
        print(f"{call_id}: count={count}, mean={total / count:.2f}")


if __name__ == "__main__":
    experiments = {"update": update, "timing": timing, "tools": tools}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=experiments)
    args = parser.parse_args()
    experiments[args.experiment]()
