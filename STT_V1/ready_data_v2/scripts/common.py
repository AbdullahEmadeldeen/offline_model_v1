"""Shared file conventions and comparison keys. Keys never replace the CTC labels."""
import csv, hashlib, json, re, unicodedata
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
CONFIG, DATA, REPORTS = (ROOT/x for x in ('config','data','reports'))
DATA.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))

def write(file,obj):
    file.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def table(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(file,rows,fields=None):
    with file.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

C=read(CONFIG/'dataset_config.yaml')  # JSON is a subset of YAML
V=read(CONFIG/'vocabulary.json')
A=read(CONFIG/'alphabet.json')
HINTS=read(CONFIG/'tts_hints.json')
HINTS.update(dict(شغل='شَغَّل',علي='عَلِّي',على='عَلَى',وطي='وَطِّي',ظبط='ظَبَّط',
                  انا='اَنَا',اخدت='اَخَدْت',الدوا='الدَّوَا',نام='نَام',اشتغل='اَشْتَغَل',اذاكر='اَذَاكِر',
                  شغلي='شَغَّلِّي',اضبط='اِضْبَط',وقف='وَقَّف',قوي='قَوِّي',فعل='فَعَّل',
                  التكيف='التَّكْيِف',تكيف='تَكْيِف',وطيلي='وَطِّيلِي',لخمسة='لِخَمْسَة'))
N=['صفر','واحد','اتنين','تلاتة','أربعة','خمسة','ستة','سبعة','تمانية','تسعة','عشرة',
   'حداشر','اتناشر','تلتاشر','أربعتاشر','خمستاشر','ستاشر','سبعتاشر','تمنتاشر','تسعتاشر',
   'عشرين']+[w+' وعشرين' for w in 'واحد اتنين تلاتة أربعة خمسة ستة سبعة تمانية تسعة'.split()]+['تلاتين']
FIXED=('routine','care')
PARTS=('train','validation','test')
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]

def clean(s):
    return ' '.join(re.sub('[ـً-ٰٟ]','',unicodedata.normalize('NFKC',s)).split())

def canonical(s):
    return ' '.join(V['token_aliases'].get(t,t) for t in clean(s).split())

def comparison(s):
    s=canonical(s)
    for a,b in [('في الصالة','فالصالة'),('في المطبخ','فالمطبخ'),('في الحمام','فالحمام'),
                ('يا ريت','ياريت'),('شغللي','شغلي'),('تكييف','تكيف'),('تيليفزيون','تلفزيون'),
                ('تليفزيون','تلفزيون'),('ما ت','مت')]:
        if a=='ما ت':
            s=re.sub(r'\bما (ت\S+ش)\b',r'م\1',s)
        else:
            s=s.replace(a,b)
    return s.translate(str.maketrans('أإآ','ااا'))

def estimate(s):
    d=C['duration']
    return round(d['margin_seconds']+len(s.replace(' ',''))/d['letters_per_second']+s.count(' ')*d['word_gap_seconds'],2)

def tts(s):
    result=[]
    for i,t in enumerate(s.split()):
        h=HINTS.get(t,t)
        if t=='قوي' and 'ده قوي' in s: h='قَوِي'
        if t=='اطفي': h='اِطْفِي'
        result.append(h if clean(h)==t else t)
    return ' '.join(result)

def record(s,category,template,device='',action='',room='',value='',subset=''):
    scope='transcript_only'
    if device:
        scope={'NONE':'no_room','EXTRA':'extra_context'}.get(room,'mock_installed')
    return dict(prompt_id='v2_'+digest(s),category=category,prompt_text=s,tts_text=tts(s),
                transcript=s,split='',review_status='pending_review',subset=subset,template=template,
                device=device,action=action,room=room,setting=str(value),scope=scope,
                estimated_seconds=f'{estimate(s):.2f}',split_group='',tts_allowed='',unseen_template='')

def quota(weights,n):
    out={k:round(n*v/sum(weights.values())) for k,v in weights.items()}
    out[max(weights,key=weights.get)]+=n-sum(out.values())
    return out
