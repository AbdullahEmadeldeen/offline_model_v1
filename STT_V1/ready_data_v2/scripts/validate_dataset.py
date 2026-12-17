"""Recompute the audit from disk. Exit nonzero on integrity or coverage errors."""
import json, re
from itertools import combinations
from common import (C,V,A,N,PARTS,FIXED,DATA,REPORTS,Counter,defaultdict,clean,canonical,
                    comparison,estimate,digest,table,save,write,quota)
from split_dataset import clusters,near_keys

def coverage(entries,counts):
    missing=sorted(k for k,v in counts.items() if not v)
    return dict(total=len(entries),covered=len(entries)-len(missing),
                percent=round(100*(1-len(missing)/len(entries)),2),missing=missing,frequency=counts)

def words_report(rows,entries,canon=False):
    freq=Counter()
    normal=canonical if canon else lambda x:x
    for r in rows:
        w=normal(r['transcript']).split()
        freq.update(w)
        freq.update(a+' '+b for a,b in zip(w,w[1:]))
    return coverage(entries,{x:freq[normal(x)] for x in entries})

def reason(w):
    if w=='احد': return 'Ambiguous unaccented form. Use واحد for one and حد for someone.'
    if w in ('ف','ل'): return 'Detached clitic, use attached forms or في.'
    if w.startswith('و') and w not in ('واحد','واحدة','ولا','وضع','ونص','وعشرين','وتلاتين','وتسعين'):
        return 'Chained command form excluded from V1.'
    if w in ('اذا','احد','طالب','هل','اثنين','ثلاثة','ثمانية','ثلاثين'):
        return 'Formal or low-priority wording in this context.'
    if w.startswith('مت') or w.endswith('ش'): return 'Small repair set only.'
    return 'Absent from selected natural contexts. Review before extending.'

def home_checks(r):
    d,a,room,v,s=[r[k] for k in ('device','action','room','setting','transcript')]
    cfg=V['devices']
    cap=cfg['capabilities'].get(d,{})
    if a not in cap.get('actions',[]): return 'invalid action or device'
    if room not in (*cfg['installed'][d],'NONE','EXTRA'): return 'invalid mock room'
    if r['scope']!={'NONE':'no_room','EXTRA':'extra_context'}.get(room,'mock_installed'): return 'invalid scope'
    if bool(v)!=(a=='SET'): return 'setting field mismatch'
    if v:
        lo,hi=cap['number_range']
        if not v.isdigit() or not lo<=int(v)<=hi: return 'setting out of range'
        if not re.search(r'(?:^| )ل?'+N[int(v)]+r'(?: (?:لو سمحت|كده|من فضلك|بس|دلوقتي))?$',s): return 'spoken setting mismatch'
    if re.search(r'\bو(?:شغل|افتح|اقفل|اطفي|طفي|ولع|زود|وطي|خلي|ظبط|وقف|علي)\S*',s): return 'chained action'
    hints={'FAN':'مروحة','BELL':'جرس','LIGHT':'نور|لمبة|لمبات|إضاءة|أنوار',
           'TV':'ت[ي]?ل[ي]?فزيون|شاشة|صوت','AC':'تكيي?ف|مكيف|حرارة'}
    if not re.search(hints[d],s): return 'unexpected device wording'
    if a in ('INCREASE','DECREASE','SET') and d=='TV' and 'صوت' not in s: return 'missing volume'
    if a in ('INCREASE','DECREASE') and d=='AC' and 'درجة' not in s: return 'missing temperature'
    if 'سرعة' in s.split() and d!='FAN': return 'unexpected speed'
    if 'حرارة' in s.split() and d!='AC': return 'unexpected temperature'
    if any(w in s.split() for w in ('ولع','تولع','ولعلي','ولعه','ولعها')) and d!='LIGHT': return 'invalid lighting verb'
    if d=='BELL' and re.search(r'\b(?:سرعة|درجة|حرارة|صوت)\b',s): return 'bell level'
    if re.search('(?:سرعة .*تكييف|حرارة .*مروحة|تولع المروحة|ولع التكييف|درجة لمبة|مستوى شاشة)',s):
        return 'implausible operation'

def audio_audit(rows,errors):
    records=table(DATA/'recordings.csv')
    index={r['prompt_id']:r for r in rows}
    files={r['recording_id']:r for r in records}
    ownership={}
    if len(files)!=len(records): errors.append('Duplicate recording IDs')
    for r in records:
        key=r['recording_id']
        p=r['split']
        src=index.get(r['prompt_id'])
        if not src or p not in PARTS or src['split'] not in (p,'fixed'): errors.append('Recording split '+key)
        if not key or not r['speaker_id'] or not re.fullmatch('[a-fA-F0-9]{64}',r['audio_sha256']):
            errors.append('Recording metadata '+key)
        if p!='train' and (r['source']!='real' or r['parent_recording_id']):
            errors.append('Non-original evaluation audio '+key)
        for col in ('speaker_id','audio_sha256','tts_voice_id','root_recording_id'):
            val=r[col]
            if val and ownership.setdefault((col,val),p)!=p: errors.append('Cross-split '+col+' '+key)
        for col in ('parent_recording_id','root_recording_id'):
            if r[col] and files.get(r[col],{}).get('split')!=p: errors.append('Parent mismatch '+key)
    return dict(rows=len(records),scope='Metadata only. Audio verification and speaker audit pending.')

def audit():
    rows=table(DATA/'all_prompts.csv')
    errors=[]
    warnings=[]
    parts={p:[r for r in rows if r['split']==p] for p in (*PARTS,'fixed')}
    train=parts['train']
    if sum(map(len,parts.values()))!=len(rows): errors.append('Unknown split')
    lines=(DATA/'all_prompts.jsonl').read_text(encoding='utf8').splitlines()
    if list(map(json.loads,lines))!=rows: errors.append('CSV and JSONL differ')
    for part,g in parts.items():
        file='fixed_phrases' if part=='fixed' else part
        if table(DATA/(file+'.csv'))!=g: errors.append('Manifest mismatch '+part)
    for cat in FIXED:
        if sorted(C[cat])!=sorted(r['transcript'] for r in parts['fixed'] if r['category']==cat):
            errors.append('Fixed phrase mismatch '+cat)
    counts=Counter(r['category'] for r in rows)
    if counts!={**C['counts'],**{cat:len(C[cat]) for cat in FIXED}}: errors.append('Wrong category counts')
    dist={part:Counter(r['category'] for r in g) for part,g in parts.items()}
    for cat,n in C['counts'].items():
        for part,expected in quota(C['ratios'],n).items():
            if abs(dist[part][cat]-expected)>max(2,n*.015): errors.append('Imbalanced '+part+' '+cat)
    raw=[r['transcript'] for r in rows]
    duplicates={name:len(raw)-len(set(map(fn,raw))) for name,fn in
                [('exact',str),('normalized',canonical),('comparison',comparison)]}
    if any(duplicates.values()): errors.append('Duplicate text')
    if len({r['prompt_id'] for r in rows})!=len(rows): errors.append('Duplicate ID')
    groups=clusters(rows)
    edges=defaultdict(list)
    badgroups=0
    idparts=defaultdict(set)
    for g in groups:
        if len({r['split'] for r in g})>1 or len({r['split_group'] for r in g})>1: badgroups+=1
        for r in g:
            idparts[r['split_group']].add(r['split'])
            for k in set(near_keys(r)): edges[k].append(r['prompt_id'])
    pairs=sorted({tuple(sorted(ab)) for ids in edges.values() for ab in combinations(ids,2)})
    if badgroups or any(len(x)>1 for x in idparts.values()): errors.append('Near-duplicate leakage')
    allowed=set(A['tokens'][1:])
    chars=Counter()
    trainchars=Counter(''.join(r['transcript'] for r in train))
    if A['blank_id']!=0 or A['space_id']!=1 or len(allowed)!=37 or A['num_classes']!=38: errors.append('Alphabet drift')
    if allowed-set(trainchars): errors.append('Missing train letters '+str(sorted(allowed-set(trainchars))))
    templates=Counter()
    trainframes={r['template'] for r in train}
    review=[]
    settings=defaultdict(Counter)
    matrix=defaultdict(Counter)
    actions=defaultdict(Counter)
    for r in rows:
        k=r['prompt_id']
        s=r['transcript']
        flags=[]
        chars.update(s)
        if not s or s!=clean(s) or set(s)-allowed: errors.append('Invalid label '+k)
        if r['prompt_text']!=s or clean(r['tts_text'])!=s: errors.append('Text divergence '+k)
        if k!='v2_'+digest(s) or r['review_status']!='pending_review': errors.append('ID or review '+k)
        if (r['category'] in FIXED)!=(r['split']=='fixed'): errors.append('Fixed routing '+k)
        if (r['split']=='train')!=(r['tts_allowed']=='true'): errors.append('TTS split '+k)
        if (r['split'] in PARTS[1:] and r['template'] not in trainframes)!=(r['unseen_template']=='true'):
            errors.append('Unseen template mismatch '+k)
        if estimate(s)>C['duration']['max_seconds'] or estimate(s)!=float(r['estimated_seconds']):
            errors.append('Duration '+k)
        if estimate(s)>=C['duration']['review_seconds']: flags.append('time a slow read')
        if r['category']=='home':
            issue=home_checks(r)
            if issue: errors.append(issue+' '+s)
            d=r['device']
            actions[d][r['action']]+=1
            matrix[d][r['room']]+=1
            if r['setting']: settings[d][r['setting']]+=1
            templates[r['template']]+=1
        if r['scope']=='extra_context': flags.append('outside mock room matrix')
        if r['subset']=='repair': flags.append('verify negation or correction')
        if r['category'] in FIXED: flags.append('verify literal app trigger')
        if s=='انا داخل نام': flags.append('confirm نام versus أنام before recording')
        if re.search(r'\b(?:ثلاثة|اثنين|ثمانية|ثلاثين|التكيف|تكيف|بصالة)\b',s):
            flags.append('check dialect or spelling')
        if not flags and r['unseen_template']=='true': flags.append('held-out wording')
        if flags: review.append({a:r[a] for a in ('prompt_id','split','transcript','tts_text','estimated_seconds')}|{'check':' / '.join(flags)})
    for d,cap in V['devices']['capabilities'].items():
        if set(cap['actions'])-actions[d].keys(): errors.append('Missing action '+d)
        if set(V['devices']['installed'][d])-matrix[d].keys(): errors.append('Missing location '+d)
        if cap['number_range']:
            lo,hi=cap['number_range']
            for i in range(lo,hi+1):
                if not any(r['device']==d and r['setting']==str(i) for r in train):
                    errors.append('Missing train setting '+d+' '+str(i))
    for t,n in templates.items():
        if n>C['template_warning_fraction']*counts['home']: warnings.append('Frequent frame '+t)
    core=words_report(rows,V['core'])
    core_train=words_report(train,V['core'])
    if core_train['missing']: errors.append('Missing training core '+str(core_train['missing']))
    references={}
    for name,entries in [('ok_raw',V['encoder_ok_word_counts']),('all_encoder',V['encoder_all_word_counts']),('selection',V['words_to_select'])]:
        references[name]={}
        for mode in ('literal','alias_aware'):
            result=words_report(rows,entries,mode=='alias_aware')
            result['omissions']={w:('Project spelling alias of '+canonical(w) if mode=='literal' and
                canonical(w)!=w else reason(w)) for w in result['missing']}
            references[name][mode]=result
    unseen={p:Counter(r['template'] for r in parts[p] if r['unseen_template']=='true') for p in PARTS[1:]}
    for letter in sorted(allowed):
        if 0<trainchars[letter]<10: warnings.append(f'Only {trainchars[letter]} training occurrences of {letter}. Collect varied speakers.')
    if not all(unseen.values()): errors.append('No held-out construction in an evaluation split')
    audio=audio_audit(rows,errors)
    report=dict(total=len(rows),unique=len(set(raw)),counts=counts,split_counts=dist,
        seed=C['seed'],core=core,train_core=core_train,references=references,
        words=Counter(' '.join(raw).split()),characters=chars,train_characters=trainchars,
        missing_characters=sorted(allowed-chars.keys()),unsupported=sorted(chars.keys()-allowed),
        word_length_histogram=Counter(len(s.split()) for s in raw),
        character_length_histogram=Counter(map(len,raw)),estimated_max_seconds=max(map(estimate,raw)),
        char_pairs=Counter(s[i:i+2] for s in raw for i in range(len(s)-1)),
        word_pairs=Counter(a+' '+b for s in raw for a,b in zip(s.split(),s.split()[1:])),
        first_words=Counter(s.split()[0] for s in raw),last_words=Counter(s.split()[-1] for s in raw),
        duplicates=duplicates,near_pairs=len(pairs),example_pairs=pairs[:20],cross_split_groups=badgroups,
        cluster_sizes=Counter(map(len,groups)),actions=actions,settings=settings,room_counts=matrix,
        scope=Counter(r['scope'] for r in rows),home_templates=templates,unseen_frames=unseen,
        repair_counts=Counter(r['split'] for r in rows if r['subset']=='repair'),
        audio=audio,review_rows=len(review),warnings=warnings,errors=errors)
    write(REPORTS/'coverage_report.json',report)
    save(REPORTS/'manual_review.csv',review)
    summary(report,parts)
    print(len(rows),{k:len(v) for k,v in parts.items()},'Core:',core_train['percent'],'Review:',len(review))
    if errors: raise SystemExit('\n'.join(errors[:25]))
    print('Text checks passed.',warnings)

def summary(report,parts):
    refs=report['references']
    lines=['# EMBER · Egyptian Arabic recording prompts','',
        'Text audit result **'+('FAIL' if report['errors'] else 'PASS')+'**. All prompts await review. No audio or training is included.','',
        '| Collection | Train | Validation | Test | Fixed | All |','|---|---:|---:|---:|---:|---:|']
    for cat in [*C['counts'],*FIXED]:
        lines.append('| '+cat+' | '+' | '.join(str(report['split_counts'][p][cat]) for p in parts)+' | '+str(report['counts'][cat])+' |')
    lines+=['| **Total** | '+' | '.join(str(len(g)) for g in parts.values())+' | '+str(report['total'])+' |',
            '', '## Vocabulary and text integrity','',
            '| Reference | Matched | Coverage |','|---|---:|---:|']
    for label,obj in [('Canonical OK words in train',report['train_core']),('Canonical OK words overall',report['core'])]+[
            (label+' · '+mode,refs[key][mode]) for key,label in [('ok_raw','Raw OK forms'),('all_encoder','All Encoder forms'),('selection','Reviewed word list')] for mode in ('literal','alias_aware')]:
        lines.append(f"| {label} | {obj['covered']} / {obj['total']} | {obj['percent']}% |")
    lines+=['','The denominator uses Arabic word forms from all 12,000 Encoder examples. Core uses OK examples, explicit project spelling aliases and no detached ف or ل. The separate selection list includes phrases counted by contiguous whole words. BPE fragments and digits are outside these word metrics.',
        '',f"Training covers {len(report['train_characters'])-1} Arabic characters and space. CTC blank has ID 0 and space has ID 1. The 38 classes come from the reviewed generated alphabet.",
        '',f"Exact duplicates {report['duplicates']['exact']}. Normalized duplicates {report['duplicates']['normalized']}. The comparison rules linked {report['near_pairs']} pairs and found {report['cross_split_groups']} groups crossing splits.",
        '',f"Longest estimated read {report['estimated_max_seconds']} s. Review queue {report['review_rows']} rows. Timing, accent, occasional formal number variants and TTS hints require listening.",
        '','## Source review','',
        'The current STT draft and revised CSV contain 3,200 prompts each, including 303 routine and 123 care rows. The newly authored bank keeps nine and five literal phrases. It drops expanded triggers, chained actions, emergency dialogues, repeated wake calls and awkward combinations such as «درجة لمبة» and «مستوى شاشة».',
        '', 'The Encoder installation is a mock matrix. Home metadata checks the device, action, room and setting. Extra contexts and room-free requests are marked separately. No row grants permission to actuate a device.',
        '', '## Evaluation','',
        'Validation holds out location-first questions such as «في الصالة ممكن تشغل المروحة». Test holds out object-first requests with a pronoun and دلوقتي. Related rows travel together. The repair subset tests whether meaning-changing words survive transcription.',
        '', 'The JSON report lists word counts, omissions, alias-aware matches, character and boundary pairs, templates, split groups and setting frequencies. The manual review CSV prioritizes rows for listening. The phrase «انا داخل نام» is preserved literally and should be confirmed before recording.',
        '', 'Speaker separation is pending. Check actual recording IDs, speakers, family origins and audio hashes before evaluation.']
    if report['errors'] or report['warnings']: lines+=['','## Findings','',*['- '+e for e in report['errors']+report['warnings']]]
    (REPORTS/'dataset_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__': audit()
