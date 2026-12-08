"""Command-line entry points for evidence verification and experiment reproduction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import digest


def project_root() -> Path:
    """Locate assets in an editable checkout, regardless of the working directory."""
    return Path(__file__).resolve().parents[2]


def verify_assets(project: Path) -> int:
    """Verify the byte identity of the included source data and recorded studies."""
    manifest = json.loads((project / "reference/checksums.json").read_text())
    for name, expected in manifest.items():
        candidate = (project / name).resolve()
        if not candidate.is_relative_to(project.resolve()):
            raise ValueError(f"Asset path escapes the project: {name}")
        if digest(candidate) != expected:
            raise ValueError(f"Asset checksum mismatch: {name}")
    return len(manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=project_root())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Recompute checks against the committed reference results")
    run = sub.add_parser("run", help="Reproduce the complete fixed-protocol experiment")
    run.add_argument("--search-mode", choices=["recorded", "fresh"], default="recorded")
    run.add_argument("--output-dir", type=Path, default=Path("outputs/reproduction"))
    run.add_argument(
        "--strict-reference",
        action="store_true",
        help="Require exact reference-environment agreement",
    )
    figures = sub.add_parser("figures", help="Rebuild figures from saved results")
    figures.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    project = args.project_dir.resolve()

    if args.command == "verify":
        from .validation import validate_run

        assets = verify_assets(project)
        result = validate_run(project, check_model=False, save=False)
        print(json.dumps({"assets_verified": assets, **result}, indent=2))
    elif args.command == "run":
        from .experiment import Experiment
        from .plots import build_figures
        from .validation import validate_run

        verify_assets(project)
        experiment = Experiment(
            project,
            args.output_dir,
            fresh_search=args.search_mode == "fresh",
            strict_reference=args.strict_reference,
        )
        result = experiment.run()
        build_figures(experiment.root)
        validation = validate_run(experiment.root, strict_reference=args.strict_reference)
        print(
            json.dumps({"holdout": result["final"], "checks_passed": validation["count"]}, indent=2)
        )
        print("Artifacts:", experiment.root)
    elif args.command == "figures":
        from .plots import build_figures

        build_figures(args.run_dir.resolve() if args.run_dir else project)
        print("Figures rebuilt.")
    return 0
