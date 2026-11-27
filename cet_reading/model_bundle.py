"""Versioned model bundles for the local practice application."""
from pathlib import Path
import hashlib
import json

import joblib
import sklearn

from .data import DataError, fingerprint, model_rows
from .study import Study

SOURCE_FILES = ('experiments.py', 'classification.py', 'baseline.py', 'study.py', 'workflow.py',
                'operations.py', 'holdout.py', 'data.py', 'model_bundle.py')


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_bundle(dataset, directory, classifier_config=None, workflow_config=None):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise DataError("Choose a new model directory to preserve existing versions.")
    study = Study(dataset, classifier_config=classifier_config, workflow_config=workflow_config)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "model.joblib"
    joblib.dump({"classifier": study.model, "retriever": study.retriever,
                 "recommendation_vectorizer": study.recommendation_vectorizer,
                 "classifier_config": study.classifier_config, 'workflow_config': study.workflow_config}, path)
    configuration = {
        'classifier': study.classifier_config,
        'workflow': study.workflow_config,
        'recommendation_features': 'independent train-only stem plus options TF-IDF (1,2)',
        'source_sha256': {name: file_hash(Path(__file__).with_name(name))
                          for name in SOURCE_FILES},
    }
    configuration_sha = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    version_sha = hashlib.sha256((fingerprint(dataset) + configuration_sha).encode()).hexdigest()
    info = {
        "version": "reading-cls-" + version_sha[:12],
        "bundle_schema_version": 3,
        "configuration": configuration, "configuration_sha256": configuration_sha,
        "dataset_id": dataset["dataset_id"], "dataset_sha256": fingerprint(dataset),
        "training_kind": dataset["kind"],
        "annotation_provenance": dataset.get("annotation_provenance", dataset["kind"]),
        "training_questions": len(model_rows(dataset, "train")),
        "training_passages": sum(p["split"] == "train" for p in dataset["passages"]),
        "training_exams": sorted({p['exam_type'] for p in dataset['passages'] if p['split'] == 'train'}),
        "fit_partition": "train", "sklearn_version": sklearn.__version__,
        "model_sha256": file_hash(path),
    }
    (directory / "manifest.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return info


def load_bundle(dataset, directory):
    directory = Path(directory)
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if info["dataset_sha256"] != fingerprint(dataset):
        raise DataError("Model training dataset differs from the selected dataset.")
    if info["sklearn_version"] != sklearn.__version__:
        raise DataError("Model scikit-learn version differs. Rebuild the model bundle.")
    if info.get('bundle_schema_version', 1) >= 2:
        configuration_sha = hashlib.sha256(json.dumps(info['configuration'], sort_keys=True).encode()).hexdigest()
        if info['configuration_sha256'] != configuration_sha:
            raise DataError('Model configuration checksum differs from its manifest')
    if info.get('bundle_schema_version', 1) >= 3:
        if set(info['configuration']['source_sha256']) != set(SOURCE_FILES):
            raise DataError('Model runtime source list differs from this release')
        for name, expected in info['configuration']['source_sha256'].items():
            if file_hash(Path(__file__).with_name(name)) != expected:
                raise DataError(f'Model runtime source changed: {name}; rebuild in a new directory')
    path = directory / "model.joblib"
    if info["model_sha256"] != file_hash(path):
        raise DataError("Model bundle checksum differs from its manifest.")
    # Bundle files are local project outputs. Only load trusted model directories.
    components = joblib.load(path)
    if info.get('bundle_schema_version', 1) >= 2:
        if (components.get('classifier_config') != info['configuration']['classifier']
                or components.get('workflow_config') != info['configuration'].get('workflow')
                or components.get('recommendation_vectorizer') is None):
            raise DataError('Serialized model configuration differs from its manifest')
    return components, info

