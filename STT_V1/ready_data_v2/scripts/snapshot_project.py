"""Refresh the portable project reference. Only this optional step needs PyYAML."""
import collections, csv, hashlib, json, re, sys
from pathlib import Path
import yaml

base = Path(__file__).resolve().parents[1]
p = Path(sys.argv[1]).resolve()
s = p / 'STT_V1'
dst = base / 'config'
dst.mkdir(exist_ok=True)
hashes = {}

def read(path):
    data = path.read_bytes()
    hashes[path.relative_to(p).as_posix()] = hashlib.sha256(data).hexdigest()
    return data.decode('utf-8-sig')

def save(name, obj):
    (dst/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def words(rows):
    return collections.Counter(x for row in rows for x in re.findall('[ء-ي]+', row['text'].replace('ّ','')))

lex = yaml.safe_load(read(p/'data/definitions/lexicon.yaml'))
devices = yaml.safe_load(read(p/'configs/devices.yaml'))
aliases = json.loads(read(s/'data/definitions/orthography.json'))['token_aliases']
tts = json.loads(read(s/'data/definitions/tts_tashkeel.json'))['tokens']
alphabet = json.loads(read(s/'data/generated/alphabet_draft.json'))
save('alphabet.json',alphabet)
selected = json.loads(read(p/'data/stt/v1/words_to_select.json'))
tokenizer = json.loads(read(p/'artifacts/tokenizer.json'))['model']
rows = []
counts = {}
for part in ('train','val','test'):
    batch = list(map(json.loads,read(p/f'data/generated/{part}.jsonl').splitlines()))
    counts[part] = collections.Counter(r['target']['status'] for r in batch)
    rows.extend(batch)
ok = words(r for r in rows if r['target']['status']=='OK')
other = words(rows)
old = list(csv.DictReader(read(s/'data/generated/prompts_draft.csv').splitlines()))
revised = list(csv.DictReader(read(s/'prompts_revised.csv').splitlines()))
for file in [p/'data/definitions/templates.yaml',p/'data/definitions/negative_templates.yaml',
             s/'scripts/build_prompts_v2.py',s/'configs/data_v1.json',s/'apply_revised_prompts.py']:
    read(file)
core = sorted({aliases.get(x,x) for x in ok} - {'ف','ل'})
save('vocabulary.json',dict(encoder_counts=counts, encoder_ok_word_counts=ok, encoder_all_word_counts=other,
   core=core, excluded_ok={'ف':'Detached preposition. Use في and attached forms.',
   'ل':'Detached prefix. Use natural attached forms.'}, words_to_select=selected,token_aliases=aliases,
   devices=devices,lexicon=lex,tokenizer=dict(kind=tokenizer['type'],size=len(tokenizer['vocab']),
   merges=len(tokenizer['merges']),single_chars=[x for x in tokenizer['vocab'] if len(x)==1]),
   previous_categories=collections.Counter(r['category'] for r in old),
   revised_matches_draft=[r['transcript'] for r in revised]==[r['transcript'] for r in old],
   source_sha256=hashes))
save('tts_hints.json',tts)
print(len(ok),len(other),len(selected),len(core),' '.join(core))
