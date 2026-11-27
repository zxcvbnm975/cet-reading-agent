"""Run with python -m cet_reading --help."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

from .data import DataError, read_json, validate


def main(argv=None):
    parser = argparse.ArgumentParser(description="CET reading practice and pilot tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="Validate data, annotations and group splits")
    check.add_argument("dataset", type=Path)
    ingest = commands.add_parser("import-data", help="Import a validated dataset into SQLite")
    ingest.add_argument("dataset", type=Path)
    ingest.add_argument("--database", type=Path, default=Path("data/private/pilot.db"))
    submit = commands.add_parser("grade", help="Submit an objective practice attempt")
    submit.add_argument("dataset", type=Path)
    submit.add_argument("attempt", type=Path)
    submit.add_argument("--database", type=Path, default=Path("data/private/pilot.db"))
    submit.add_argument("--session-id", default=None)
    submit.add_argument("--learner-id", default="local-demo")
    fit = commands.add_parser("train", help="Run a fixed TF-IDF/logistic baseline experiment")
    fit.add_argument("dataset", type=Path)
    fit.add_argument("--output", type=Path, required=True)
    web = commands.add_parser("serve", help="Start the local reading practice app")
    web.add_argument("--source", type=Path)
    web.add_argument("--demo", action="store_true", help="Use the authored demo bank")
    web.add_argument("--dataset", type=Path)
    web.add_argument("--model-dir", type=Path)
    web.add_argument("--database", type=Path)
    web.add_argument("--port", type=int, default=8765)
    prepare = commands.add_parser("prepare-ui", help="Apply the reading extension to the pinned UI")
    prepare.add_argument("--source", type=Path)
    build = commands.add_parser("build-model", help="Build a versioned real-question model bundle")
    build.add_argument("--dataset", type=Path)
    build.add_argument("--classifier-config", type=Path, help="Frozen classifier selection JSON")
    build.add_argument("--workflow-config", type=Path, help="Frozen workflow adoption JSON")
    build.add_argument("--output", type=Path, required=True)
    commands.add_parser("release-status", help="Verify the current release, model, data and evidence hashes")
    args = parser.parse_args(argv)
    try:
        if args.command == "release-status":
            from .release import current
            print(json.dumps(current(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "build-model":
            from .model_bundle import save_bundle
            from .upstream import training_dataset
            selection = read_json(args.classifier_config) if args.classifier_config else None
            config = selection['classifier_config'] if selection is not None else None
            selected_dataset = training_dataset(args.dataset)
            workflow_selection = read_json(args.workflow_config) if args.workflow_config else None
            workflow_config = workflow_selection['workflow_config'] if workflow_selection else None
            if selection is not None:
                from .data import fingerprint
                if selection['dataset_sha256'] != fingerprint(selected_dataset):
                    raise DataError('Classifier selection dataset differs from the chosen dataset')
            if workflow_selection is not None:
                from .data import fingerprint
                if workflow_selection['dataset_sha256'] != fingerprint(selected_dataset):
                    raise DataError('Workflow selection dataset differs from the chosen dataset')
            print(json.dumps(save_bundle(selected_dataset, args.output, config, workflow_config),
                             ensure_ascii=False, indent=2))
            return 0
        if args.command == "prepare-ui":
            from .upstream import DEFAULT_SOURCE, prepare_ui
            prepare_ui((args.source or DEFAULT_SOURCE).resolve())
            return 0
        if args.command == "serve":
            from .upstream import DEFAULT_SOURCE, ROOT, launch
            name = "reading-agent-demo.db" if args.demo else "reading-agent.db"
            launch(
                (args.source or DEFAULT_SOURCE).resolve(), args.dataset,
                args.database or ROOT / "data/private" / name, args.port, args.demo, args.model_dir,
            )
            return 0
        dataset = read_json(args.dataset)
        if args.command == "validate":
            result = validate(dataset)
        elif args.command == "import-data":
            from .storage import import_dataset
            result = import_dataset(args.database, dataset)
        elif args.command == "grade":
            from .storage import submit as submit_attempt
            result = submit_attempt(
                args.database, dataset, read_json(args.attempt),
                args.session_id or str(uuid4()), args.learner_id)
        else:
            if args.output.exists():
                raise DataError("Experiment output already exists; select a new output directory")
            from .experiments import train
            report = train(dataset, args.output)
            result = {
                "purpose": report["purpose"], "warning": report["warning"],
                "report": str(args.output / "evaluation.json"),
                "model": str(args.output / "classifier.joblib"),
            }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (DataError, OSError, ImportError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())

