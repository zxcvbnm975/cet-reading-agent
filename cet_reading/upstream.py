"""Run the original CET Practice app with our four-level reading extension."""
from contextlib import closing
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from .data import DataError, read_json
from .study import Study

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "2e6c3234ba0b38d5adc8cb6e839d6f0cf6be591b"
DEFAULT_SOURCE = ROOT / "artifacts/upstream" / f"cet-practice-{COMMIT}"
RELEASE_NAME = "CET-Practice-v1.5.0-Windows-x64-NoAudio.zip"
RELEASE = ROOT / "artifacts" / RELEASE_NAME
CHECKSUMS = ROOT / "artifacts/cet-practice-v1.5.0-SHA256SUMS.txt"
DEMO = ROOT / "data/demo/reading_demo.json"
DIRECTIONS = re.compile(r"\bQuestions\s+\d+\s+(?:to|and)\s+\d+\s+are\s+based\s+on\s+the\s+following\s+passage\.?", re.I)


def prepare_ui(source=DEFAULT_SOURCE):
    src = source / "frontend/src"
    edits = {
        "App.tsx": [
            ("const BRAND = '英语研习室'",
             "const PROJECT_TITLE = '英语真题练习平台'\nconst BRAND = PROJECT_TITLE"),
            ("document.title = `${title} · ${BRAND}`",
             "document.title = `${title} · ${PROJECT_TITLE}`"),
        ],
        "pages/Practice.tsx": [
            ("import { SessionSaver", "import AgentPanel, { AgentHistory } from '../components/AgentPanel'\nimport { SessionSaver"),
            ('{submitted && result && <ResultHero result={result} exam={exam} paper={paperRow(paper.paper_key)} fullMode={fullMode}/>}',
             '{submitted && result && <ResultHero result={result} exam={exam} paper={paperRow(paper.paper_key)} fullMode={fullMode}/>}\n      {submitted && <AgentHistory sessionId={Number(sid)}/>}'),
            (
                "              </Fragment>\n            )\n          })}",
                """              {submitted && examOf(q) === 'cet4' && (q.section === 'reading1' || q.section === 'reading2')
                && result?.detail?.[q.uid]?.verdict === 'wrong' && (
                  <AgentPanel sessionId={Number(sid)} uid={q.uid} key={q.uid}/>
                )}
              </Fragment>
            )
          })}""",
            ),
        ],
        "components/MaterialPanel.tsx": [
            ("const paragraphs = [0, ...cuts", "const paragraphs: string[] = c.study_paragraphs || [0, ...cuts"),
            ('<p className="reading-paragraph">{p}</p>', '<p className="reading-paragraph" id={"study-paragraph-" + (i + 1)}>{p}</p>'),
        ],
        "exam.ts": [
            ("fallback: Exam = 'cet6'", "fallback: Exam = 'cet4'"),
            ("export function paperTitle(row: PaperLike | string | null | undefined): string {",
             "export function paperTitle(row: PaperLike | string | null | undefined): string {\n"
             "  const demoKey = typeof row === 'string' ? row : row?.paper_key\n"
             "  if (demoKey?.startsWith('cet4-demo-')) return '自编阅读 · ' + demoKey.slice(10)"),
        ],
    }
    for name, replacements in edits.items():
        target = src / name
        content = target.read_text(encoding="utf-8")
        if name == 'App.tsx' and 'const PROJECT_TITLE =' in content:
            content = content.replace("const PROJECT_TITLE = '英语考试错题分析与专项训练 Agent'",
                                      "const PROJECT_TITLE = '英语真题练习平台'")
            content = content.replace("const BRAND = '英语研习室'", "const BRAND = PROJECT_TITLE")
        if name == 'pages/Practice.tsx':
            content = content.replace("import AgentPanel from '../components/AgentPanel'", "import AgentPanel, { AgentHistory } from '../components/AgentPanel'")
        for before, after in replacements:
            if after in content:
                continue
            if content.count(before) != 1:
                raise DataError(f"Cannot apply integration to {name}; expected the pinned source.")
            content = content.replace(before, after)
        target.write_text(content, encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "integration/AgentPanel.tsx", src / "components/AgentPanel.tsx")
    index = source / 'frontend/index.html'
    content = index.read_text(encoding='utf-8')
    content = content.replace('<title>英语研习室</title>', '<title>英语真题练习平台</title>')
    content = content.replace('content="英语研习室：', 'content="英语真题练习平台：')
    index.write_text(content, encoding='utf-8', newline='\n')


def load_original_bank(destination):
    if destination.exists():
        return
    if not RELEASE.is_file() or not CHECKSUMS.is_file():
        raise DataError("Official release or checksum missing. Run with --demo for authored examples.")
    names = {
        line.split(maxsplit=1)[1].strip().lstrip("*"): line.split()[0].lower()
        for line in CHECKSUMS.read_text(encoding="utf-8-sig").splitlines()
        if len(line.split(maxsplit=1)) == 2
    }
    with RELEASE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != names.get(RELEASE_NAME):
        raise DataError("Official release checksum did not match.")
    with zipfile.ZipFile(RELEASE) as archive:
        candidates = [name for name in archive.namelist()
                      if name == "seed/cet6.db" or name.endswith("/seed/cet6.db")]
        if len(candidates) != 1:
            raise DataError("Could not uniquely locate the question database inside the release.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(".partial")
        try:
            with archive.open(candidates[0]) as member, partial.open("wb") as output:
                shutil.copyfileobj(member, output)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)


def seed_demo(db, dataset):
    with closing(db.connect()) as conn, conn:
        for number, passage in enumerate(dataset["passages"], 1):
            paper_key = f"cet4-demo-{number:02}"
            cursor = conn.execute(
                "INSERT OR IGNORE INTO papers(paper_key,year,month,set_no,exam_type,has_reading1) "
                "VALUES (?, ?, ?, ?, 'cet4', 1)", (paper_key, 2026, 11, number),
            )
            if cursor.rowcount == 0:
                continue
            paper_id = cursor.lastrowid
            paragraphs = [item["text"] for item in passage["paragraphs"]]
            material = {"passage": "\n\n".join(paragraphs), "study_paragraphs": paragraphs}
            conn.execute(
                "INSERT INTO section_materials(paper_id,section,group_key,content_json) "
                "VALUES (?, 'reading1', 'main', ?)", (paper_id, json.dumps(material)),
            )
            questions = [q for q in dataset["questions"] if q["passage_id"] == passage["passage_id"]]
            for index, q in enumerate(questions):
                options = [{"key": letter, "text": text} for letter, text in q["options"].items()]
                conn.execute(
                    "INSERT INTO questions(uid,paper_id,paper_key,section,q_no,q_index,qtype,group_key,"
                    "stem,options_json,answer,answer_source,analysis_text) "
                    "VALUES (?,?,?,'reading1',?,?,'mcq','main',?,?,?,?,?)",
                    (q["question_id"], paper_id, paper_key, 46 + index, index, q["stem"],
                     json.dumps(options), q["reference_answer"], "本项目自编材料", q.get("reference_explanation")),
                )


def paragraphs_for(material, offsets):
    if material.get("study_paragraphs"):
        return material["study_paragraphs"]
    text = material.get("passage", "")
    if offsets:
        utf16 = text.encode("utf-16-le")
        cuts = [0, *(offset * 2 for offset in offsets), len(utf16)]
        chunks = [utf16[start:end].decode("utf-16-le", errors="replace")
                  for start, end in zip(cuts, cuts[1:])]
    else:
        chunks = [text]
    return [clean for chunk in chunks if (clean := DIRECTIONS.sub(" ", chunk).strip())]


def read_catalog(db, offsets):
    passages = {}
    by_section = {}
    questions = []
    with closing(db.connect()) as conn:
        material_rows = conn.execute(
            "SELECT p.paper_key,m.section,m.group_key,m.content_json "
            "FROM section_materials m JOIN papers p ON p.id=m.paper_id "
            "WHERE p.exam_type='cet4' AND m.section IN ('reading1','reading2')"
        ).fetchall()
        question_rows = conn.execute(
            "SELECT q.* FROM questions q JOIN papers p ON p.id=q.paper_id "
            "WHERE p.exam_type='cet4' AND q.section IN ('reading1','reading2') AND q.qtype='mcq'"
        ).fetchall()
    for row in material_rows:
        key = f"{row['paper_key']}:{row['section']}"
        group = row["group_key"] or "main"
        identifier = f"{key}:{group}"
        paragraphs = paragraphs_for(json.loads(row["content_json"] or "{}"), offsets.get(key))
        if not paragraphs:
            continue
        by_section.setdefault(key, []).append(identifier)
        normalized = " ".join(re.findall(r"\w+", " ".join(paragraphs).casefold()))
        passages[identifier] = {
            "passage_id": identifier, "title": row["paper_key"],
            "duplicate_group_id": hashlib.sha256(normalized.encode()).hexdigest(),
            "paragraphs": [{"paragraph_id": f"p{i}", "text": p} for i, p in enumerate(paragraphs, 1)],
        }
    for row in question_rows:
        key = f"{row['paper_key']}:{row['section']}"
        identifier = f"{key}:{row['group_key'] or 'main'}"
        if identifier not in passages:
            choices = by_section.get(key, [])
            identifier = choices[0] if len(choices) == 1 else f"{key}:main"
        if identifier not in passages or not row["stem"]:
            continue
        options = {o["key"]: o["text"] for o in json.loads(row["options_json"] or "[]")
                   if isinstance(o.get("text"), str)}
        if not set("ABCD") <= options.keys():
            continue
        questions.append({
            "question_id": row["uid"], "passage_id": identifier,
            "stem": row["stem"], "options": options,
            "reference_answer": row["answer"], "reference_explanation": row["analysis_text"],
            "status": "reviewed" if row["status"] == "ok" else "needs_review",
        })
    return list(passages.values()), questions


def training_dataset(dataset_path=None, demo=False):
    if dataset_path is not None:
        return read_json(dataset_path)
    if demo:
        return read_json(DEMO)
    from .real_data import ANNOTATIONS, dataset_from_labels, sample
    passages, questions, _ = sample()
    labels = ANNOTATIONS / "simulated_review/labels_ai_simulated.json"
    return dataset_from_labels(passages, questions, labels)


def launch(source, dataset_path, database, port, demo, model_dir=None):
    if not (source / "frontend/dist/index.html").is_file():
        raise DataError("Original UI is not built. Follow the setup commands in README.md.")
    sys.path[:0] = [str(source), str(ROOT / "artifacts/upstream-python")]
    import uvicorn
    from fastapi import HTTPException
    from pydantic import BaseModel

    bank = ROOT / "data/private/cet-practice-release.db"
    if not demo:
        load_original_bank(bank)
        if not database.exists():
            database.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bank, database)

    os.environ.update(CET6_PROJECT_DIR=str(source), CET6_DB_PATH=str(database.absolute()),
                      CET_AUDIO_EDITION="NoAudio")
    from backend.app import db
    from backend.app.main import app

    db.init_db()
    report_path = source / "data/import-report.json"
    if not report_path.exists():
        report_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "seed/import-report.json", report_path)
    offsets = read_json(source / "frontend/src/readingParagraphs.json")
    from .model_bundle import load_bundle, save_bundle
    from .data import fingerprint
    from .checkpoint import digest
    from .holdout import body, sha, shingles, similarity, load_manifest
    from .agent_api import install
    from uuid import uuid4

    # Back up the complete SQLite snapshot before introducing history tables.
    with closing(db.connect()) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='agent_runs'").fetchone() is None:
            import sqlite3
            backup = ROOT / 'artifacts/workflow-backups' / (database.stem + '-' + uuid4().hex[:8] + '.db')
            backup.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(backup)) as target:
                conn.backup(target)
    study, model_error = None, None
    model_info = {'version': 'unavailable'}
    release_info = None
    try:
        active = ROOT / 'annotations/workflow_experiment/active.json'
        if not demo and dataset_path is None and model_dir is None and (ROOT / 'annotations/releases/current.json').exists():
            from .release import current
            release_info = current()
            dataset_path = ROOT / release_info['dataset']
            model_dir = ROOT / release_info['model_dir']
        elif not demo and dataset_path is None and model_dir is None and active.exists():
            if digest(active) != active.with_suffix('.sha256').read_text().strip():
                raise DataError('Active workflow profile checksum mismatch')
            profile = read_json(active)
            dataset_path = (ROOT / profile['dataset']).resolve()
            model_dir = (ROOT / profile['model_dir']).resolve()
            if not dataset_path.is_relative_to(ROOT) or not model_dir.is_relative_to(ROOT):
                raise DataError('Active workflow paths must remain inside the project')
        dataset = training_dataset(dataset_path, demo)
        if demo:
            seed_demo(db, dataset)
        if model_dir is None:
            model_dir = ROOT / 'artifacts/models' / fingerprint(dataset)[:12]
            if not model_dir.exists():
                save_bundle(dataset, model_dir)
        components, model_info = load_bundle(dataset, model_dir)
        if release_info is None and not demo and (ROOT / 'annotations/releases/current.json').exists():
            from .release import current
            try:
                registered = current()
            except (DataError, OSError, KeyError, TypeError):
                registered = None
            if (registered and model_dir.resolve() == (ROOT / registered['model_dir']).resolve()
                    and dataset_path is not None and Path(dataset_path).resolve() == (ROOT / registered['dataset']).resolve()):
                release_info = registered
        model_info = {**model_info, 'release': {
            'id': release_info['release_id'] if release_info else 'authored_demo' if demo else 'explicit_or_legacy_unregistered',
            'registered': release_info is not None,
            'independent_human_evaluation': release_info['independent_human_evaluation'] if release_info else 'not_claimed',
            'evaluations': release_info.get('evaluations', []) if release_info else [],
        }}
        catalog = read_catalog(db, offsets)
        reserved_ids = set()
        if components.get('workflow_config') and not demo:
            reserved = list(load_manifest()['quarantined_passages'])
            prospective = ROOT / 'annotations/evaluation/prospective_v1.json'
            if prospective.exists() or prospective.with_suffix('.sha256').exists():
                reserved.extend(load_manifest(prospective)['quarantined_passages'])
            reserved_hashes = {p['normalized_body_sha256'] for p in reserved}
            reserved_passages = {p['passage_id'] for p in reserved}
            reserved_terms = [shingles(p) for p in catalog[0] if p['passage_id'] in reserved_passages]
            for p in catalog[0]:
                if (p['passage_id'] in reserved_passages or sha(body(p)) in reserved_hashes
                        or any(similarity(shingles(p), terms) >= .75 for terms in reserved_terms)):
                    reserved_passages.add(p['passage_id'])
            for q in catalog[1]:
                if q['passage_id'] in reserved_passages:
                    q['status'] = 'needs_review'
                    reserved_ids.add(q['question_id'])
            # Honor disputed annotations without changing the upstream source bank.
            blocked_ids = {q.get('source_question_id', q['question_id']) for q in dataset['questions'] if q['status'] != 'reviewed'}
            for q in catalog[1]:
                if q['question_id'] in blocked_ids:
                    q['status'] = 'needs_review'
            catalog = (catalog[0], [q for q in catalog[1] if q['question_id'] not in reserved_ids])
        study = Study(dataset, catalog=catalog, bundle=components)
        study.reserved_question_ids = reserved_ids
    except (DataError, OSError, ValueError, KeyError, TypeError) as exc:
        model_error = str(exc)
        print('Reading analysis unavailable: ' + model_error)
    install(app, db, study, model_info, model_error)
    uvicorn.run(app, host='127.0.0.1', port=port)
