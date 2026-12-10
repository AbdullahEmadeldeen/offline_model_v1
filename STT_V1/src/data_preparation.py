"""Review-only STT text preparation shared by notebook and CLI."""
import csv
import hashlib
import itertools
import json
import random
import string
import unicodedata
from collections import Counter
from pathlib import Path
from orthography import canonicalize, diacritize_for_tts


def normalize_transcript(text):
    text = unicodedata.normalize('NFKC', text)
    text = ''.join(c for c in text if c != 'ـ' and not (
        unicodedata.category(c) == 'Mn' and 'ARABIC' in unicodedata.name(c, '')))
    return ' '.join(text.split())


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def make_prompts(definitions, limit=20, seed=42):
    if not isinstance(limit, int) or limit < 1:
        raise ValueError('Family limit must be a positive integer')
    rows, seen = [], set()
    ids = [f['id'] for f in definitions['families']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate family IDs')

    def add(text, family, category):
        plain_text = normalize_transcript(text)
        text = canonicalize(plain_text)
        if not text:
            raise ValueError(f'Empty prompt in {family}')
        if text in seen:
            return  # Orthographic aliases are not separate acoustic training targets.
        seen.add(text)
        rows.append({'prompt_id': 'p_' + hashlib.sha256(text.encode()).hexdigest()[:16],
                     'prompt_text': diacritize_for_tts(plain_text), 'transcript': text,
                     'family_id': family, 'category': category,
                     'review_status': 'pending', 'usage': 'train_candidate'})

    for family in definitions['families']:
        fields = sorted({name for _, name, _, _ in string.Formatter().parse(family['pattern']) if name})
        slots = {**definitions['slots'], **family.get('slots', {})}
        bindings = family.get('bindings', [{}])
        candidates = set()
        for binding in bindings:
            free = [key for key in fields if key not in binding]
            for values in itertools.product(*(slots[key] for key in free)):
                candidates.add(family['pattern'].format(**binding, **dict(zip(free, values))))
        candidates = sorted(candidates)
        rng = random.Random(f"{seed}:{family['id']}")
        for text in sorted(rng.sample(candidates, min(limit, len(candidates)))):
            add(text, family['id'], family['category'])
    for example in definitions['examples']:
        add(example['text'], 'authored_' + example['category'], example['category'])
    return rows


def prepare(root):
    root = Path(root)
    config_path = root / 'configs/data_v1.json'
    config = read_json(config_path)
    vocab_path = root / config['vocabulary_path']
    definitions_path = root / config['definitions_path']
    words = read_json(vocab_path)
    if not isinstance(words, list) or not words or any(not isinstance(w, str) or not w.strip() for w in words):
        raise ValueError('Vocabulary must contain nonempty strings')
    normalized = sorted(set(canonicalize(w) for w in words))
    rows = make_prompts(read_json(definitions_path), config['max_prompts_per_family'], config['seed'])
    texts = [r['transcript'] for r in rows]
    counts = {entry: sum(f' {entry} ' in f' {text} ' for text in texts) for entry in normalized}
    known_words = {w for entry in normalized for w in entry.split()}
    spoken_words = Counter(w for text in texts for w in text.split())
    tokens = ['<blank>', ' '] + sorted(set(' '.join(normalized + texts)) - {' '})
    alphabet = {'status': 'draft_not_frozen', 'blank_id': 0, 'space_id': 1,
                'num_classes': len(tokens), 'tokens': tokens,
                'source': 'selected vocabulary and draft prompts; review before training'}
    report = {
        'status': 'draft_text_only_not_full_vocabulary_coverage',
        'source_hashes': {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                         [('vocabulary', vocab_path), ('definitions', definitions_path), ('config', config_path),
                          ('orthography', root / 'data/definitions/orthography.json'),
                          ('tashkeel', root / 'data/definitions/tts_tashkeel.json')]},
        'raw_entries': len(words), 'normalized_unique_entries': len(normalized),
        'prompt_count': len(rows), 'class_count_including_blank': len(tokens),
        'with_standalone_fi': sum('في' in text.split() for text in texts),
        'without_standalone_fi': sum('في' not in text.split() for text in texts),
        'family_counts': dict(sorted(Counter(r['family_id'] for r in rows).items())),
        'category_counts': dict(sorted(Counter(r['category'] for r in rows).items())),
        'covered_entries_count': sum(count > 0 for count in counts.values()),
        'uncovered_entries': [entry for entry, count in counts.items() if not count],
        'entry_prompt_counts': counts,
        'outside_vocabulary_words': sorted(set(spoken_words) - known_words),
        'raw_entry_to_canonical': {w: canonicalize(w) for w in words},
        'raw_entries_covered_via_canonical': sum(counts[canonicalize(w)] > 0 for w in words),
        'word_counts': dict(sorted(spoken_words.items())), 'audio_count': 0,
    }
    return rows, alphabet, report


def write_outputs(root, rows, alphabet, report):
    root = Path(root)
    output, reports = root / 'data/generated', root / 'reports'
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with (output / 'prompts_draft.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'prompts_draft.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')
    for path, value in [(output / 'alphabet_draft.json', alphabet), (reports / 'data_audit.json', report)]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
