"""Export benchmark cases, or run an integrated application via a supplied factory."""
import argparse
import importlib
import json
from pathlib import Path

from ..contracts import default_settings
from .benchmark import benchmark_cases, prepare_benchmark
from .report import export_report, summarize
from .runner import ComparisonEvaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-cases", type=Path, help="Write the reference cases for GUI import; no API calls.")
    parser.add_argument("--factory", help="module:callable returning a fully integrated M1 Application with evaluator attached")
    parser.add_argument("--output", type=Path, default=Path(".local/m8-evaluation"))
    parser.add_argument("--settings", type=Path, help="Optional JSON Settings; default shared settings otherwise")
    args = parser.parse_args()
    if not args.export_cases and not args.factory:
        parser.error("supply --export-cases or --factory")
    if args.export_cases:
        args.export_cases.parent.mkdir(parents=True, exist_ok=True)
        args.export_cases.write_text(json.dumps(benchmark_cases(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {len(benchmark_cases())} benchmark cases to {args.export_cases}")
    if args.factory:
        module, sep, name = args.factory.partition(":")
        if not sep:
            parser.error("--factory must be module:callable")
        app = getattr(importlib.import_module(module), name)()
        if not isinstance(app.evaluator, ComparisonEvaluator):
            raise ValueError("The application factory must attach the M8 ComparisonEvaluator first.")
        settings = json.loads(args.settings.read_text(encoding="utf-8")) if args.settings else default_settings()
        cases = prepare_benchmark(app.index, settings)
        rows = app.evaluator.run(cases, settings)
        export_report(args.output, rows, app.evaluator.last_metadata)
        print(json.dumps(summarize(rows), indent=2))
        print(f"Full results and failed cases: {args.output}")


if __name__ == "__main__":
    main()
