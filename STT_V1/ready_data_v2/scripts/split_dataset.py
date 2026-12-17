"""Group related text first. Reserve rare training words, then allocate whole groups."""
import json, random, re
from common import (C,V,DATA,PARTS,FIXED,Counter,defaultdict,comparison,digest,save,table,quota)

def near_keys(r):
    s=comparison(r['transcript'])
    yield 'exact '+s
    if r['category'] in FIXED: return
    # Group variants of a request that differ only in courtesy, location spelling or fillers.
    s0=re.sub(r'\b(لو سمحت|لو تكرمت|يا مساعد|بعد اذنك|من فضلك|بالله عليك|دلوقتي|حالا|بسرعة|بس|كده|ياريت|ممكن|ينفع|تقدر|عايزك|عاوزك|محتاجك|شوية|سنة|حبة|كمان)\b',' ',s)
    s0=re.sub(r'\b[بف](الصالة|المطبخ|الحمام)\b',r'في \1',s0)
    s0=re.sub(r'\b(باوضة|بغرفة)\b',lambda m:'في '+m[0][1:],s0)
    s0=' '.join(s0.replace('اللي في','في').replace(' رقم ',' ').split())
    if s0 and r['category']=='home':
        # Align polite verb inflections while retaining action, device, room and value.
        words=s0.split()
        forms={'تفتح':'افتح','تشغل':'شغل','تطفي':'اطفي','طفي':'اطفي','تقفل':'اقفل','تولع':'ولع',
               'توقف':'وقف','تفعل':'فعل','تظبط':'ظبط','اظبط':'ظبط','اضبط':'ظبط','تضبط':'ظبط',
               'تزود':'زود','تقلل':'قلل','ترفع':'ارفع','توطي':'وطي','تعلي':'علي','تهدي':'هدي',
               'تخلي':'خلي','تخفف':'خفف','تنزل':'نزل','تقوي':'قوي','شغلي':'شغل','افتحلي':'افتح',
               'اقفللي':'اقفل','طفيلي':'اطفي','اطفيلي':'اطفي','عليلي':'علي','وطيلي':'وطي',
               'قلللي':'قلل','زودلي':'زود','خليلي':'خلي','ظبطلي':'ظبط','اظبطلي':'ظبط','اضبطلي':'ظبط'}
        yield 'base '+' '.join(forms.get(w,w) for w in words)
    # One-character deletion neighborhoods catch minor orthographic variations.
    if len(s)>=12:
        yield 'edit '+s
        for i in range(len(s)): yield 'edit '+s[:i]+s[i+1:]

def clusters(rows):
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    index={}
    for i,row in enumerate(rows):
        for key in near_keys(row):
            j=index.setdefault(key,i)
            parent[root(i)]=root(j)
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[root(i)].append(r)
    return list(groups.values())

def assign(rows):
    rng=random.Random(C['seed'])
    groups=clusters(rows)
    rng.shuffle(groups)
    assigned={}
    def mark(i,part):
        assigned[i]=part
        group=groups[i]
        gid='g_'+digest('|'.join(sorted(r['prompt_id'] for r in group)))
        for r in group:
            r.update(split=part,split_group=gid,tts_allowed=str(part=='train').lower())
    for i,g in enumerate(groups):
        if g[0]['category'] in FIXED: mark(i,'fixed')
    # Reserve full syntactic frames unseen in training and separate correction examples.
    for part,frame in [('validation','في {r} ممكن {t} {o}'),('test','{o} {p} دلوقتي')]:
        for i,g in enumerate(groups):
            if i not in assigned and any(r['template']==frame for r in g): mark(i,part)
        for i in [i for i,g in enumerate(groups) if i not in assigned and any(r['subset']=='repair' for r in g)][:4]:
            mark(i,part)
    features=defaultdict(list)
    for i,g in enumerate(groups):
        for r in g:
            s=r['transcript']
            for t in sorted(set(s.split())&set(V['core'])): features['w '+t].append(i)
            for ch in sorted(set(s)): features['c '+ch].append(i)
            if r['device']:
                features['a '+r['device']+' '+r['action']+' '+r['setting']].append(i)
                if r['scope']=='mock_installed': features['r '+r['device']+' '+r['room']].append(i)
    for name,ids in sorted(features.items(),key=lambda v:(len(v[1]),v[0])):
        if any(assigned.get(i)=='train' for i in ids): continue
        free=[i for i in ids if i not in assigned]
        if free: mark(min(free,key=lambda i:len(groups[i])),'train')
    # Keep a minimum pool for infrequent letters when enough independent prompts exist.
    for ch in sorted({c for r in rows for c in r['transcript']}):
        ids=sorted(set(features['c '+ch]))
        if len(ids)>60: continue
        count=sum(r['transcript'].count(ch) for i in ids if assigned.get(i)=='train' for r in groups[i])
        for i in ids:
            if count>=10: break
            if i not in assigned:
                mark(i,'train')
                count+=sum(r['transcript'].count(ch) for r in groups[i])
    for part in ('validation','test'):
        for cat,count in C['counts'].items():
            target=quota(C['ratios'],count)[part]
            need=target-sum(1 for r in rows if r['split']==part and r['category']==cat)
            pool=[i for i,g in enumerate(groups) if i not in assigned and all(r['category']==cat for r in g)]
            rng.shuffle(pool)
            for i in pool:
                if need<=0: break
                if len(groups[i])<=need:
                    mark(i,part)
                    need-=len(groups[i])
    for i in range(len(groups)):
        if i not in assigned: mark(i,'train')
    train={r['template'] for r in rows if r['split']=='train'}
    for r in rows:
        r['unseen_template']=str(r['split'] in PARTS[1:] and r['template'] not in train).lower()
    return rows

def publish(rows):
    from validate_dataset import audit
    for r in rows: r['split']=''
    assign(rows)
    rec=DATA/'recordings.csv'
    if not rec.exists():
        save(rec,[],('recording_id,prompt_id,audio_path,actual_transcript,transcript,speaker_id,age_group,accent_region,speaking_speed,mic_distance,environment,is_non_speech,collection_bucket,source,tts_engine,tts_voice_id,session_id,parent_recording_id,root_recording_id,audio_sha256,split,review_status').split(','))
    save(DATA/'all_prompts.csv',rows)
    (DATA/'all_prompts.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
    for part in (*PARTS,'fixed'):
        name='fixed_phrases' if part=='fixed' else part
        save(DATA/(name+'.csv'),[r for r in rows if r['split']==part])
    audit()

if __name__=='__main__': publish(table(DATA/'all_prompts.csv'))
