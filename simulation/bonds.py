"""Sample square-lattice Bernoulli bond percolation."""

import argparse
import json
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Lattice:
    size: int
    horizontal: tuple[int, ...]
    vertical: tuple[int, ...]

    def __post_init__(self):
        length = self.size * (self.size - 1)
        if self.size < 1 or any(len(bonds) != length for bonds in
                                (self.horizontal, self.vertical)):
            raise ValueError("Expected L >= 1 and L*(L-1) bonds per orientation")
        if any(bond not in (0, 1) for bond in self.horizontal + self.vertical):
            raise ValueError("Bonds must be encoded as 0 or 1")

    @classmethod
    def from_record(cls, record):
        return cls(record["size"], tuple(record["horizontal"]), tuple(record["vertical"]))

    def open_edges(self):
        for index, occupied in enumerate(self.horizontal):
            if occupied:
                row, column = divmod(index, self.size - 1)
                vertex = row * self.size + column
                yield vertex, vertex + 1
        for vertex, occupied in enumerate(self.vertical):
            if occupied:
                yield vertex, vertex + self.size


def sample(size: int, probability: float, rng: random.Random) -> Lattice:
    if size < 1 or not 0 <= probability <= 1:
        raise ValueError("Expected L >= 1 and 0 <= p <= 1")
    length = size * (size - 1)
    horizontal = tuple(int(rng.random() < probability) for _ in range(length))
    vertical = tuple(int(rng.random() < probability) for _ in range(length))
    return Lattice(size, horizontal, vertical)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--p", type=float, required=True)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.samples < 1 or args.size < 1 or not 0 <= args.p <= 1:
        parser.error("Expected positive size and sample count, and 0 <= p <= 1")
    rng = random.Random(args.seed)
    for _ in range(args.samples):
        lattice = sample(args.size, args.p, rng)
        print(json.dumps({"size": lattice.size, "p": args.p,
                          "horizontal": lattice.horizontal, "vertical": lattice.vertical}))


if __name__ == "__main__":
    main()
