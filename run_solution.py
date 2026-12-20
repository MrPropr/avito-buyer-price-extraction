"""Train the final Avito model and generate answer.csv from the supplied archive."""
from argparse import ArgumentParser
from pathlib import Path

from avito17 import run


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="ZIP with train.csv, val.csv and test.csv")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment_17"))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Data archive not found: {args.data}")
    result = run(args.data, args.output)
    answer = args.output / "answer.csv"
    if not answer.is_file():
        raise RuntimeError("Training completed without answer.csv")
    print("Answer:", answer.resolve())
    print("Reports:", result)


if __name__ == "__main__":
    main()
