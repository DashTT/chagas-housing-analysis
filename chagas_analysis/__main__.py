"""Command-line entry point for aggregate research reports."""

import argparse
import json
import platform
from decimal import Decimal, InvalidOperation
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from .classification import evaluate_models
from .clustering import analyze_profiles
from .data import SCHEMA_VERSION, load_questionnaire, require_local_path


def parse_budget(text: str) -> float:
    try:
        requested = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("--screening-budget must be a number") from None
    if not requested.is_finite() or not 0 < requested <= 1:
        raise argparse.ArgumentTypeError("--screening-budget must be in (0, 1]")
    budget = float(requested)
    if Decimal(str(budget)) != requested:
        raise argparse.ArgumentTypeError("--screening-budget would lose precision")
    return budget


def build_report(arguments: argparse.Namespace) -> dict:
    if arguments.output:
        require_local_path(arguments.output)
        if arguments.output == arguments.data:
            raise ValueError("The report cannot overwrite the input CSV.")
        if arguments.output.suffix != ".json":
            raise ValueError("--output must use a lowercase .json extension.")
    prepared = load_questionnaire(arguments.data)
    if arguments.output and arguments.output.exists() and arguments.output.samefile(
        arguments.data
    ):
        raise ValueError("The report cannot overwrite the input CSV.")

    classification = evaluate_models(
        prepared.features, prepared.target, arguments.seed, arguments.screening_budget
    )
    return {
        "input": "authorized_local_questionnaire",
        "provenance": {
            "schema_version": SCHEMA_VERSION,
            "source_sha256": prepared.source_sha256,
            "local_file_modified_utc": prepared.local_file_modified_utc,
            "python": platform.python_version(),
            "packages": {
                name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")
            },
        },
        "quality": prepared.quality,
        "classification": classification,
        "clustering": analyze_profiles(prepared.features, prepared.target, arguments.seed),
    }


def write_report(path: Path, payload: str) -> None:
    """Replace the destination only after the entire report has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".json.tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Authorized local questionnaire CSV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--screening-budget", type=parse_budget, default=0.4,
                        help="Maximum share to screen in validation (default: 0.4)")
    parser.add_argument("--output", type=Path, help="Optional local .json report")
    arguments = parser.parse_args()

    if not 0 <= arguments.seed < 2**32:
        parser.error("--seed must be an integer between 0 and 4294967295")

    try:
        payload = json.dumps(build_report(arguments), indent=2, allow_nan=False)
        if arguments.output:
            write_report(arguments.output, payload)
        else:
            print(payload)
    except ValueError as error:
        parser.error(str(error))
    except OSError:
        parser.error("Cannot write the aggregate JSON report.")


if __name__ == "__main__":
    main()
