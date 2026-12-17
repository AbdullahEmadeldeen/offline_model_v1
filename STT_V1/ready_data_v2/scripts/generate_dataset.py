"""Rebuild text manifests with a local RNG and independent, editable family weights."""
import random
from common import (C, V, FIXED, CONFIG, DATA, N, quota, comparison, estimate, record, Counter, save)

# Each object has an annexed form, definite form and grammatical gender.
NOUNS={
 'LIGHT':['نور','نور','نور','لمبة','لمبة','إضاءة','اللمبات','الأنوار'],
 'FAN':['مروحة'],'AC':['تكييف']*7+['مكيف'],
 'TV':['تلفزيون']*8+['شاشة','شاشة'],'BELL':['جرس']}
ROOMS={'LIVING_ROOM':['الصالة'],'KITCHEN':['المطبخ'],'BATHROOM':['الحمام'],
       'BEDROOM':['أوضة النوم']*3+['غرفة النوم'],
       'KIDS_ROOM':['أوضة الولاد','أوضة الأطفال','غرفة الأولاد','غرفة الأطفال']}
for i in range(1,5):
    ROOMS['ROOM'+str(i)]=[a+N[i] for a in ('أوضة ','أوضة ','أوضة رقم ','غرفة رقم ','غرفة ')]
VERBS={
 'LIGHT':[['ولع','افتح','شغل'],['طفي','اطفي','اقفل'],['زود','علي','قوي'],['وطي','خفف','قلل']],
 'FAN':[['شغل','افتح'],['طفي','اقفل','وقف','اطفي'],['زود','علي','ارفع'],['قلل','وطي','هدي']],
 'TV':[['شغل','افتح'],['اقفل','طفي','اطفي'],['علي','زود','ارفع'],['وطي','قلل','هدي']],
 'AC':[['شغل','افتح'],['اقفل','طفي','اطفي','وقف'],['ارفع','زود','علي'],['نزل','قلل','وطي']],
 'BELL':[['شغل','فعل'],['اقفل','وقف']]}
T=dict(zip('شغل افتح ولع اقفل طفي اطفي وقف فعل زود ارفع علي قوي وطي خفف قلل هدي نزل ظبط خلي اظبط اضبط'.split(),
           'تشغل تفتح تولع تقفل تطفي تطفي توقف تفعل تزود ترفع تعلي تقوي توطي تخفف تقلل تهدي تنزل تظبط تخلي تظبط تضبط'.split()))
LI=dict(zip('شغل افتح ولع اقفل طفي اطفي وقف زود ارفع علي وطي قلل نزل ظبط خلي اظبط اضبط'.split(),
            'شغللي افتحلي ولعلي اقفللي طفيلي اطفيلي وقفلي زودلي ارفعلي عليلي وطيلي قلللي نزلي ظبطلي خليلي اظبطلي اضبطلي'.split()))
ACTIONS=['TURN_ON','TURN_OFF','INCREASE','DECREASE','SET']
FRAMES=[
 '{v} {o}','{v} {o}','{v} {o} لو سمحت','لو سمحت {v} {o}','{v} {o} دلوقتي',
 'ممكن {t} {o}','ممكن {t} {o}','{v} {o} كده','{l} {o}','{l} {o} لو سمحت',
 'بعد اذنك {v} {o}','{v} {o} من فضلك','ينفع {t} {o}','يا ريت {t} {o}',
 'عايزك {t} {o}','تقدر {t} {o}','{v} {o} بس','من فضلك {v} {o}',
 'عاوزك {t} {o}','ممكن {t} {o} دلوقتي','{v} {o} حالا','ياريت {t} {o}',
 'محتاجك {t} {o}','{l} {o} كده','{v} {o} بسرعة','لو تكرمت {v} {o}',
 'بعد اذنك {l} {o}','{v} {o} بعد اذنك','ممكن بس {t} {o}','يا مساعد {v} {o}']
REL=['{v} {o} شوية','ممكن {t} {o} شوية','{v} {o} حبة','{v} {o} سنة',
     '{v} {o} كمان شوية','{l} {o} شوية','{v} {o} شوية لو سمحت','{v} {o} كمان',
     'لو سمحت {v} {o} شوية','{v} {o} حبة صغيرة','ممكن {t} {o} حبة']
SET_FRAMES=['{v} {o}','{v} {o} لو سمحت','ممكن {t} {o}','{l} {o}','لو سمحت {v} {o}',
            'عايزك {t} {o}','بعد اذنك {v} {o}','{v} {o} كده','{v} {o} من فضلك',
            'ينفع {t} {o}','{v} {o} بس','يا ريت {t} {o}','{v} {o} دلوقتي']
def proposal(rng,d,a,number):
    pick=rng.choice
    rooms=V['devices']['installed'][d]
    r=pick(rooms+(['LIVING_ROOM','BEDROOM'] if d!='BELL' else []))
    if rng.random() < (.30 if number else .12): r='NONE'
    place=pick(ROOMS[r]) if r!='NONE' else ''
    n=pick(NOUNS[d])
    female=n in ('لمبة','اللمبات','إضاءة','الأنوار','مروحة','شاشة')
    definite=n if n.startswith('ال') else 'ال'+n
    rel=a in ACTIONS[2:4]
    adj=rel or bool(number)
    if adj and d=='LIGHT':
        n=pick(['نور','إضاءة','إضاءة'])
        definite='ال'+n
        female=n=='إضاءة'
    if adj and d=='TV' and n=='شاشة': return
    if n=='إضاءة' and not adj and d=='LIGHT': return
    if d=='BELL' and place: style=pick(['annex','in','which'])
    elif place: style=pick(['annex']*5+['in']*3+['which']*2+['joined','possessive','front'])
    else: style='bare'
    if adj and d=='AC' and style=='possessive': return
    if d=='AC' and not adj and a=='TURN_OFF' and style=='possessive': return
    if style=='annex' and n.startswith('ال'): style='in'
    if style=='joined' and not place.startswith('ال') and not place.startswith('أوضة'): return
    if style=='joined' and place.startswith('أوضة') and 'رقم' in place: return
    if style=='possessive' and (n in ('إضاءة','الأنوار') or 'رقم' in place): return
    join=pick(['ف','ب']) if place.startswith('ال') else 'ب'
    obj={'annex':n+' '+place,'in':definite+' في '+place,
         'which':definite+' اللي في '+place,'joined':definite+' '+join+place,
         'possessive':definite+(' بتاعة ' if female else ' بتاع ')+place,
         'front':definite,'bare':definite}[style]
    if adj:
        if d=='AC': obj=pick(['درجة ','درجة حرارة '] if rel else ['','','درجة '])+obj
        if d=='FAN' and (rel or rng.random()<.55): obj='سرعة '+obj
        if d=='TV': obj='صوت '+obj
        if d=='LIGHT' and number and n=='نور' and rng.random()<.5: obj='درجة '+obj
    if number:
        v=pick(['ظبط','خلي','خلي','اظبط','اضبط'])
        obj+=' على '+N[number]
        frame=pick(SET_FRAMES)
    else:
        v=pick(VERBS[d][ACTIONS.index(a)])
        frame=pick(FRAMES+REL*3 if rel else FRAMES)
        if d=='AC' and rel and v=='وطي' and obj.startswith('درجة حرارة'): return
        if d=='LIGHT' and v=='قوي' and frame.endswith('حبة صغيرة'): return
        if d=='LIGHT' and n=='الأنوار' and v=='شغل': return
        if rel and d=='FAN' and v=='هدي': obj=obj.removeprefix('سرعة ')
        if d=='BELL' and '{l}' in frame: return
        if d!='BELL' and not adj and style in ('annex','in','which') and rng.random()<.19:
            pronoun={'LIGHT':('ولع','طفي'),'FAN':('شغل','اقفل'),'TV':('افتح','اقفل'),
                     'AC':('شغل','اقفل')}[d][ACTIONS.index(a)]+('ها' if female else 'ه')
            frame=pick(['{o} {p}','{o} {p} لو سمحت','{o} {p} دلوقتي'])
            return frame.format(o=obj,p=pronoun),frame,style,r
    if '{l}' in frame and v not in LI: return
    if style=='front':
        frame=pick(['في {r} {v} {o}','في {r} {v} {o} لو سمحت','في {r} ممكن {t} {o}'])
    s=frame.format(o=obj,v=v,t=T[v],l=LI.get(v),r=place)
    return s,frame,style,r

def bank():
    for line in (CONFIG/'phrases.txt').read_text(encoding='utf8').splitlines():
        if not line or line.startswith('#'): continue
        if line.startswith('['):
            cat,*tags=line[1:-1].split()
            continue
        for text in line.split('|'):
            if cat=='home':
                yield record(text,cat,'authored_'+tags[1],*tags,subset='authored')
            else: yield record(text,cat,tags[0],subset=tags[0])

def numerical():
    for i in range(1,31):
        yield N[i],'spoken_number'
        if i<=4:
            for room in ('أوضة ','غرفة ','أوضة رقم ','غرفة رقم '):
                yield room+N[i],'room_number'
        if i<=12:
            hour='الساعة '+('واحدة' if i==1 else N[i])
            for end in ('',' ونص',' إلا ربع',' وربع'):
                yield hour+end,'clock'+end
        if i<=10:
            for prefix in ('الصوت على ','سرعة المروحة على ','الإضاءة على ','المستوى رقم ',
                           'صوت التلفزيون على ','المروحة على ','درجة النور على ','مستوى الصوت '):
                yield prefix+N[i],prefix
        if i>=16:
            for prefix in ('التكييف على ','درجة الحرارة ','المكيف على ','حرارة الأوضة ','درجة التكييف '):
                yield prefix+N[i],prefix
            yield N[i]+' درجة','degrees'

def build():
    rng=random.Random(C['seed'])
    rows=[]
    seen=set()
    def take(row):
        key=comparison(row['transcript'])
        if key in seen or float(row['estimated_seconds'])>C['duration']['max_seconds']: return False
        rows.append(row)
        seen.add(key)
        return True
    for cat in FIXED:
        for s in C[cat]:
            if not take(record(s,cat,'fixed_'+cat,subset='fixed')): raise ValueError(s)
    base=list(bank())
    for cat in ['short','everyday','numbers']:
        limit=C['counts'][cat]
        pool=[r for r in base if r['category']==cat]
        if cat=='numbers':
            pool.extend(record(s,cat,f.strip(),subset='numeric_phrase') for s,f in numerical())
        rng.shuffle(pool)
        # Keep the narrow repair set and uncommon source forms before sampling other anchors.
        sources=set(V['core'])|set(' '.join(V['words_to_select']).split())|{'الريموت','تشغلش','تكرمت','الولاد','سؤال','بطيء','آه'}
        freq=Counter(w for r in pool for w in r['transcript'].split())
        def priority(r):
            if r['transcript'] in ('استنى ثانية','ثانية واحدة','ممكن تساعدني','الريموت فين','الجو حر النهاردة','دلوقتي','أنا فالبلكونة','ثواني بس','ثانية من فضلك'): return -11
            if any(w in ('أيوة','لأ','معلش','مع','طالب','تبقى','كان','اذا','الآن','آسف') or 'ئ' in w or 'ؤ' in w for w in r['transcript'].split()): return -11
            if r['subset'] in ('repair','context') or r['template'] in ('room_number','spoken_number'): return -10
            return -sum(1/freq[w] for w in r['transcript'].split() if w in sources)
        if cat=='numbers':
            for i in [*range(1,11),*range(16,31)]:
                for r in pool:
                    if r['transcript'].endswith(' '+N[i]) and r['template'] in ('الصوت على','الإضاءة على','سرعة المروحة على','التكييف على'):
                        r['subset']='setting_anchor'
        pool.sort(key=lambda r:-9 if r['subset']=='setting_anchor' else priority(r))
        start=len(rows)
        for r in pool:
            if len(rows)-start>=limit: break
            take(r)
        if len(rows)-start<limit: raise ValueError(f'Expand {cat} phrase pool above {len(rows)-start}')
    for d,goal in quota(C['home_weights'],C['counts']['home']).items():
        starters=[r for r in base if r['device']==d]
        for r in starters: take(r)
        weights={'LIGHT':[31,31,12,12,14],'FAN':[27,27,14,14,18],
                 'TV':[24,24,16,16,20],'AC':[24,24,10,10,32],'BELL':[1,1]}[d]
        targets=quota(dict(zip(ACTIONS,weights)),goal)
        for a,count in targets.items():
            have=[r for r in rows if r['device']==d and r['action']==a]
            limits=V['devices']['capabilities'][d]['number_range']
            values=list(range(limits[0],limits[1]+1)) if a=='SET' else ['']
            usage=Counter(int(r['setting']) if r['setting'] else '' for r in have)
            signatures=Counter()
            if len(have)>count: raise ValueError(f'Raise quota for authored {d} {a} ({len(have)})')
            for _ in range(count-len(have)):
                number=rng.choice([x for x in values if usage[x]==min(usage.values())] if set(usage)==set(values)
                                  else [x for x in values if not usage[x]])
                for attempt in range(5000):
                    candidate=proposal(rng,d,a,number)
                    if not candidate: continue
                    s,frame,style,room=candidate
                    if 'سرعة' in s.split() and 'بسرعة' in s.split(): continue
                    if estimate(s)>4.50: continue
                    signature=(room,frame,style,number)
                    if signatures[signature]>=2: continue
                    if take(record(s,'home',frame,d,a,room,number,style)):
                        signatures[signature]+=1
                        usage[number]+=1
                        break
                else: raise ValueError((d,a,'candidate pool exhausted'))
    rng.shuffle(rows)
    return rows

if __name__=='__main__':
    from split_dataset import publish
    publish(build())
