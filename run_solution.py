"""Train U_safe_all and generate answer.csv from the Stepik dataset."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZipFile

from avito18 import run

ARCHIVES = {
    "ranks": "r_nested.zip",
    "t_cache": "avito_14_replay.zip",
    "stable": "avito_17_results.zip",
}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="ZIP with train.csv, val.csv and test.csv")
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment_18"))
    parser.add_argument("--inputs", type=Path, help="Optional local avito_18_inputs.zip")
    args = parser.parse_args()
    for path in (args.data, args.inputs):
        if path is not None and not path.is_file():
            parser.error(f"Archive not found: {path}")
    inputs = {}
    if args.inputs is not None:
        folder = args.output / "inputs"
        folder.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.inputs) as archive:
            for key, name in ARCHIVES.items():
                path = folder / name
                path.write_bytes(archive.read(name))
                inputs[key] = path
    result = run(args.data, args.output, **inputs)
    answer = args.output / "answer.csv"
    if not answer.is_file():
        raise RuntimeError("Training completed without answer.csv")
    print(answer.resolve())
    print(result.resolve())


if __name__ == "__main__":
    main()
