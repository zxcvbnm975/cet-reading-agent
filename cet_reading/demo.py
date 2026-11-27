"""Run a shareable reading workflow with authored questions and a fresh SQLite file."""
import argparse
import json
from pathlib import Path

from .data import DataError, read_json
from .model_bundle import load_bundle, save_bundle
from .storage import submit
from .study import Study

DATASET = Path(__file__).resolve().parents[1] / 'data/demo/reading_demo.json'
POLICY = read_json(DATASET.parents[2] / 'configs/demo-policy.json')
CONFIG = POLICY['workflow_config']


def run(output):
    dataset = read_json(DATASET)
    output.mkdir(parents=True, exist_ok=False)
    model_dir = output / 'model'
    save_bundle(dataset, model_dir, POLICY['classifier_config'], CONFIG)
    bundle, info = load_bundle(dataset, model_dir)
    study = Study(dataset, bundle=bundle)
    source = 'demo-library-q2'
    expected = study.questions[source]['reference_answer']
    wrong = next(letter for letter in 'ABCD' if letter != expected)
    origin = {'question_ids': [source], 'answers': {source: wrong}}
    db = output / 'demo.db'
    first = submit(db, dataset, origin, 'demo-origin')
    pending = study.analyze(source, None, None, {source})
    confirmed = study.analyze(source, 'inference', '找错依据', {source})
    if not confirmed['recommendations']:
        raise DataError('Demo recommendation unexpectedly empty')
    next_id = confirmed['recommendations'][0]['question_id']
    next_answer = study.questions[next_id]['reference_answer']
    followup = {'question_ids': [next_id], 'answers': {next_id: next_answer}}
    final = submit(db, dataset, followup, 'demo-followup')
    retry = submit(db, dataset, followup, 'demo-followup')
    reread = submit(db, dataset, origin, 'demo-origin')
    empty = study.analyze(source, 'inference', None, set(study.questions))
    if not (first['result']['wrong'] == 1 and pending['requires_confirmation']
            and not pending['recommendations'] and not confirmed['requires_confirmation']
            and confirmed['predicted_skill'] == pending['predicted_skill']
            and confirmed['evidence']['paragraphs'] and final['result']['independent_accuracy'] == 1
            and retry['already_submitted'] and reread['result'] == first['result']
            and not empty['recommendations'] and empty['recommendation_meta']['note']):
        raise DataError('The authored workflow contract failed')
    trace = {'sample_kind': 'authored_demo', 'model_sha256': info['model_sha256'],
             'source': {'id': source, 'verdict': 'wrong'},
             'requires_confirmation': pending['requires_confirmation'],
             'confirmed_skill': confirmed['effective_skill'],
             'paragraphs': [p['paragraph_id'] for p in confirmed['evidence']['paragraphs']],
             'recommendation': next_id, 'result': final['result']['details'][0]['verdict'],
             'retry_reuses_submission': retry['already_submitted'],
             'original_grade_preserved': True, 'empty_pool_handled': True}
    (output / 'trace.json').write_text(json.dumps(trace, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    try:
        print(json.dumps(run(p.parse_args().output), ensure_ascii=False, indent=2))
    except (DataError, OSError) as exc:
        p.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
