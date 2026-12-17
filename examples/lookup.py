"""Offline demonstration with a periodic toy target and synthetic costs, not a benchmark."""
from specroute import RiskPolicy, decode_budgeted


class PeriodicTarget:
    def __init__(self):
        self.cache = []

    def score(self, ids, n):
        assert ids[:len(self.cache)] == self.cache
        self.cache = list(ids)
        return [token % 6 + 1 for token in ids[-n:]]

    def checked(self, ids, n):
        return self.score(ids, n), [(5.0, 1.0)] * n

    def crop(self, length):
        del self.cache[length:]


if __name__ == "__main__":
    pattern = [1, 2, 3, 4, 5, 6]
    output, trace = decode_budgeted(
        PeriodicTarget(), None, pattern * 4, 24, (),
        {0: 10., 2: 11., 4: 12., 8: 13., "draft": 20., "lookup": 0.1},
        mode="v32_hybrid", policy=RiskPolicy(waste_fraction=1., hazard=0.),
    )
    assert output == pattern * 4
    print("Output:", output)
    print("Lookup proposals:", sum(step["proposed"] for step in trace))
