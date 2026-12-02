"""Fit and evaluate a multiclass linear model on bond configurations."""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from simulation.bonds import Lattice, sample
from simulation.crossings import crossing_count


def features(lattice):
    return lattice.horizontal + lattice.vertical + (1,)


def scores(weights, row):
    return [sum(weight for weight, value in zip(class_weights, row) if value)
            for class_weights in weights]


def predict(weights, lattice):
    logits = scores(weights, features(lattice))
    return max(range(len(logits)), key=logits.__getitem__)


def fit(size, examples, epochs, rate, rng):
    width = 2 * size * (size - 1) + 1
    weights = [[0.0] * width for _ in range(size + 1)]
    for _ in range(epochs):
        rng.shuffle(examples)
        for row, label in examples:
            active = [index for index, value in enumerate(row) if value]
            logits = scores(weights, row)
            largest = max(logits)
            exponentials = [math.exp(logit - largest) for logit in logits]
            denominator = sum(exponentials)
            for category, class_weights in enumerate(weights):
                error = (category == label) - exponentials[category] / denominator
                update = rate * error / len(active)
                for index in active:
                    class_weights[index] += update
    return weights


def train(args):
    rng = random.Random(args.seed)

    def generate(count):
        for _ in range(count):
            lattice = sample(args.size, rng.choice(args.p), rng)
            yield lattice, crossing_count(lattice)

    examples = [(features(lattice), label) for lattice, label in generate(args.samples)]
    held_out = list(generate(args.test_samples))
    weights = fit(args.size, examples, args.epochs, args.rate, rng)
    label_counts = Counter(label for _, label in examples)
    majority = max(range(args.size + 1), key=label_counts.__getitem__)
    errors = [abs(predict(weights, lattice) - label) for lattice, label in held_out]
    metrics = {
        "test_samples": len(held_out),
        "accuracy": errors.count(0) / len(errors),
        "mean_absolute_error": sum(errors) / len(errors),
        "majority_accuracy": sum(label == majority for _, label in held_out) / len(errors),
    }
    args.model.write_text(json.dumps({"size": args.size, "weights": weights}), encoding="utf-8")
    print(json.dumps(metrics))


def predict_stream(path):
    model = json.loads(path.read_text(encoding="utf-8"))
    for line in sys.stdin:
        if line.strip():
            record = json.loads(line)
            lattice = Lattice.from_record(record)
            if lattice.size != model["size"]:
                raise ValueError(f'This model expects lattice size {model["size"]}')
            record["predicted_crossings"] = predict(model["weights"], lattice)
            print(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--size", type=int, required=True)
    trainer.add_argument("--p", type=float, nargs="+", required=True)
    trainer.add_argument("--samples", type=int, default=1000)
    trainer.add_argument("--test-samples", type=int, default=250)
    trainer.add_argument("--epochs", type=int, default=20)
    trainer.add_argument("--rate", type=float, default=0.5)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--model", type=Path, required=True)
    predictor = commands.add_parser("predict")
    predictor.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "predict":
        predict_stream(args.model)
    else:
        if min(args.size, args.samples, args.test_samples, args.epochs) < 1:
            trainer.error("Size, sample counts, and epochs must be positive")
        if any(not 0 <= probability <= 1 for probability in args.p):
            trainer.error("Expected 0 <= p <= 1")
        if not math.isfinite(args.rate) or args.rate <= 0:
            trainer.error("Learning rate must be finite and positive")
        train(args)


if __name__ == "__main__":
    main()
