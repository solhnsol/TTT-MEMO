"""Summary of job 1379 'qwen_grid' (E59 [S0504-QWENREP2-FINAL]; CPU; new file; implementation thread 12/05; descriptive, no threshold). Arms NAT, V2F, V3F, ISO1 of e59_qwen_grid.py on Qwen3-4B-Base; main R1 condition = 'sqs' (--ctx to change).
MAIN (fixed before the results, e128): ISO1 - NAT R1 matched binding (context read and after the background TTT), V3F - V2F R1, pair accuracy of the name test (NAT, V2F, V3F), R8c - R8b of V2F. Seeds: mean, 95% t interval, majority sign.
Sections: R1 curves and differences; intro reads (ctx / bg / bg0 / stream-like tail; baseline W0 read the same way); generation eval; clean re-reads R8c / R8b with gold / exposed wrong / never-exposed parts and W0 levels; name test (pair difference raw and against W0, share > 0, name swap); collision read; write diagnostics; ISO1 against job 1367b (--ref DIR, scores are not bit-reproducible in PyTorch).
  python e59_qwen_grid_analyze.py --dir DIR [--ref LADDER2_DIR] [--seeds 231,232,233,234] [--ctx sqs]"""
import sys,json,os,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');REF=g('--ref');SEEDS=[int(x) for x in g('--seeds','231,232,233,234').split(',')];CX=g('--ctx','sqs');ARMS=('NAT','V2F','V3F','ISO1')
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):7.3f} (n={len(x)})'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
def load(p):return json.load(open(p)) if os.path.exists(p) else None
R={(arm,s):load(f'{D}/e59qg_{arm}_s{s}.json') for arm in ARMS for s in SEEDS};W={s:load(f'{D}/e59qg_W0_s{s}.json') for s in SEEDS};S_=[s for s in SEEDS if W[s]]
def meas(S,W0,cf):
    S=np.asarray(S,float)[:16];d=S-np.asarray(W0,float)[:16];ctl=[np.mean([d[q,cf[q].index(f)] for q in range(16) if q!=f and f in cf[q][1:12]]) for f in range(16)]
    return dict(bind=d[:,0].mean()-np.mean(ctl),acc=float(np.mean(S.argmax(1)==0)),gold=d[:,0].mean(),wrong=d[:,1:12].mean(),unexp=d[:,12:16].mean(),fam=(d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean(),lvgold=S[:,0].mean(),lvwrong=S[:,1:12].mean())
def col(fn):
    out=[]
    for s in SEEDS:
        try:out.append(fn(s))
        except (KeyError,TypeError,IndexError):out.append(np.nan)
    return np.array(out,float)
cf=lambda s:W[s]['meta']['cand_fact']
print(f'1379 qwen_grid: seeds with W0 {S_}; arm files '+' '.join(f'{arm}:{sum(R[(arm,s)] is not None for s in SEEDS)}' for arm in ARMS)+f'; R1 context {CX}; diverged: '+(' '.join(f'{k[0]}/{k[1]}' for k,v in R.items() if v and v.get('diverged')) or 'none')+'; errors: '+(' '.join(f'{k[0]}/{k[1]}' for k,v in R.items() if v and v.get('error')) or 'none'))
ES=sorted({int(e) for v in R.values() if v for e in v['reads']});LAST=max(ES) if ES else None
r1=lambda arm,e,key:col(lambda s:meas(R[(arm,s)]['reads'][str(e)][CX],W[s]['reads'][str(e)][CX],cf(s))[key])
for key,nm in (('bind','R1 matched binding'),('acc','R1 top-1 accuracy (level)'),('gold','R1 gold change'),('wrong','R1 exposed wrong change'),('fam','R1 familiarity')):
    print(f'== {nm} ({CX})')
    for e in ES:print(f'  e{e:3d}: '+' | '.join(f'{arm} {tci(r1(arm,e,key))}' for arm in ARMS))
    if key in ('bind','acc'):
        print('   differences (seed-paired)'+(' [MAIN at the last exposure: ISO1-NAT, V3F-V2F]' if key=='bind' else '')+': ISO1-NAT | V3F-V2F | V2F-NAT | V3F-NAT')
        for e in ES:print(f'  e{e:3d}: '+' | '.join(tci(r1(x,e,key)-r1(y,e,key)) for x,y in (('ISO1','NAT'),('V3F','V2F'),('V2F','NAT'),('V3F','NAT'))))
# intro
ex=lambda arm,s:(W[s] if arm=='W0' else R[(arm,s)])['extra']
def iv(arm,rd,key,base=None):
    BASE={'bg':'bg','bg0':'bg','bgS':'bgS','bgS0':'bgS','ctxS':'ctxS'}
    def f(s):
        if rd=='ctx':return meas(R[(arm,s)]['reads'][str(LAST)][CX],W[s]['reads'][str(LAST)][CX],cf(s))[key]
        b=W[s]['reads'][str(LAST)][CX] if base=='plain' else ex('W0',s)['intro'][BASE[rd]][CX];return meas(ex(arm,s)['intro'][rd][CX],b,cf(s))[key]
    return col(f)
if LAST:
    print(f'== intro reads at e{LAST} ({CX}): ctx = SQuAD as context; bg = after 8 chunks of TTT on it (NAT natural window, ISO1 empty); bg0 = NAT, empty window; ctxS / bgS / bgS0 = stream-like background tail. Baseline = W0 read the same way [bg against the plain W0 in brackets]')
    for key,nm in (('bind','matched binding'),('acc','top-1')):
        for arm in ('NAT','ISO1'):print(f'  {nm} {arm}: '+' | '.join(f'{rd} {tci(iv(arm,rd,key))}' for rd in ('ctx','bg','bg0','ctxS','bgS','bgS0') if not np.isnan(iv(arm,rd,key)).all())+f' [bg vs plain W0 {np.nanmean(iv(arm,"bg",key,"plain")):7.3f}]')
        print(f'  {nm} ISO1 - NAT'+(' [MAIN: ctx and bg]' if key=='bind' else '')+': ctx '+tci(iv('ISO1','ctx',key)-iv('NAT','ctx',key))+' | bg '+tci(iv('ISO1','bg',key)-iv('NAT','bg',key))+' | ISO1 bg - NAT bg0 '+tci(iv('ISO1','bg',key)-iv('NAT','bg0',key))+' | bgS '+tci(iv('ISO1','bgS',key)-iv('NAT','bgS',key))+' | bg - ctx: NAT '+tci(iv('NAT','bg',key)-iv('NAT','ctx',key))+' ISO1 '+tci(iv('ISO1','bg',key)-iv('ISO1','ctx',key)))
    print('  background TTT (seed mean): CE of chunk 1 -> chunk 8 | mean gradient norm')
    for arm in ('W0','NAT','ISO1'):
        for key in ('bg','bg0','bgS','bgS0'):
            xs=[ex(arm,s)['intro']['ttt'][key] for s in S_ if (arm=='W0' or R[(arm,s)]) and key in ex(arm,s).get('intro',{}).get('ttt',{})]
            if xs:print(f'    {arm} {key:4s}: {np.mean([x[0]["ce"] for x in xs]):.3f} -> {np.mean([x[-1]["ce"] for x in xs]):.3f} | {np.mean([np.mean([y["grad_norm"] for y in x]) for x in xs]):.3f}')
    for h in ('0','1'):
        print(f'  generation eval, hint {h} (greedy exact match): correct | other read fact | binding')
        for arm in ('W0','NAT','ISO1'):
            for key in ('ctx','bg','bg0'):
                v=[col(lambda s:ex(arm,s)['intro']['gen'][key][h]['rates'][k]) for k in ('correct','other_read','binding')]
                if not np.isnan(v[0]).all():print(f'    {arm} {key:3s}: '+' | '.join(tci(x) for x in v))
# clean re-reads
cv=lambda arm,v,key:col(lambda s:meas(ex(arm,s)['clean'][v],ex('W0',s)['clean'][v],cf(s))[key])
print('== clean re-reads (context = stream chunks under the clean rule; R8c own fact hidden, R8b every fact sentence hidden). W0 levels gold | exposed wrong | never exposed: '+' ; '.join(f'{v} '+' | '.join(f'{np.nanmean(col(lambda s:np.asarray(ex("W0",s)["clean"][v])[:,sl].mean())):.3f}' for sl in (slice(0,1),slice(1,12),slice(12,16))) for v in ('R8c','R8b')))
for key,nm in (('bind','matched binding'),('acc','top-1 (level)'),('gold','gold change'),('wrong','exposed wrong change'),('unexp','never-exposed change')):
    for arm in ('NAT','V2F','V3F'):print(f'  {nm} {arm}: R8c {tci(cv(arm,"R8c",key))} | R8b {tci(cv(arm,"R8b",key))} | R8c - R8b {tci(cv(arm,"R8c",key)-cv(arm,"R8b",key))}'+(' [MAIN]' if key=='bind' and arm=='V2F' else ''))
# name test
def pv(arm,v,fn):
    def f(s):
        A=np.asarray(ex(arm,s)['pair'][v],float);B=np.asarray(ex('W0',s)['pair'][v],float);return fn(A[:,0]-A[:,1],B[:,0]-B[:,1],A,B,s)
    return col(f)
def swap(d,w,A,B,s):
    P=[tuple(x) for x in W[s]['pairs']];ix={(f,g_):i for i,(f,j,g_) in enumerate(P)};v=[(d[i]+d[ix[(g_,f)]])-(w[i]+w[ix[(g_,f)]]) for (f,g_),i in ix.items() if f<g_ and (g_,f) in ix];return np.mean(v) if v else np.nan
print('== name test (two facts hidden; D = correct place - partner place, chance 0): D arm | D arm - D W0 | share of pairs D > 0 [MAIN] | name swap in the same pair (arm - W0)')
for arm in ('NAT','V2F','V3F'):
    for v in ('P2','P2b'):print(f'  {arm} {v:3s}: {tci(pv(arm,v,lambda d,w,A,B,s:d.mean()))} | {tci(pv(arm,v,lambda d,w,A,B,s:(d-w).mean()))} | {tci(pv(arm,v,lambda d,w,A,B,s:(d>0).mean()))} | {tci(pv(arm,v,swap))}')
print('  W0 share of pairs D > 0: '+' | '.join(f'{v} {tci(col(lambda s:(np.diff(np.asarray(ex("W0",s)["pair"][v]))[:,0]<0).mean()))}' for v in ('P2','P2b')))
# collision
oth=lambda j:[i for i in range(1,12) if i!=j]
def cl(v,fn):
    def f(s):
        c=ex('NAT',s)['col'];c0=ex('W0',s)['col'];return fn(np.asarray(c[v],float),np.asarray(c0[v],float),c['ctx_index'][v])
    return col(f)
print('== collision read (NAT; natural context, the asked fact\'s own mentions carry another place h): C0 nothing replaced | CU never-exposed h | CE another read fact\'s place')
for nm,fn in (('original place: NAT - W0',lambda A,B,j:(A[:,0]-B[:,0]).mean()),('context place h: NAT - W0',lambda A,B,j:(A[:,j]-B[:,j]).mean()),('other exposed wrong: NAT - W0',lambda A,B,j:(A[:,oth(j)]-B[:,oth(j)]).mean()),('(original - other exposed wrong), NAT - W0',lambda A,B,j:((A[:,0]-A[:,oth(j)].mean(1))-(B[:,0]-B[:,oth(j)].mean(1))).mean()),('top-1 = original place, NAT',lambda A,B,j:(A.argmax(1)==0).mean()),('top-1 = original place, W0',lambda A,B,j:(B.argmax(1)==0).mean()),('top-1 = context place h, NAT',lambda A,B,j:(A.argmax(1)==j).mean())):
    print(f'  {nm}: '+' | '.join(f'{v} {tci(cl(v,fn))}' for v in ('C0','CU','CE')))
# write diagnostics
print('== write diagnostics (seed mean): seconds for the 128 chunks incl. R1 reads | fact-row CE in the write stream, chunks 0-7 / 32-63 / 96-127 | place token 1 CE, chunks 96-127 | gradient norm natural part / fact part')
for arm in ARMS:
    rs=[R[(arm,s)] for s in SEEDS if R[(arm,s)]]
    if not rs:continue
    blk=lambda k,a_,b_:np.mean([np.mean([st.get(k,np.nan) if st.get(k) is not None else np.nan for st in r['steps'][a_:b_]]) for r in rs])
    print(f'  {arm}: {np.mean([r["sec_write"] for r in rs]):6.0f}s | {blk("fact_ce",0,8):.3f} / {blk("fact_ce",32,64):.3f} / {blk("fact_ce",96,128):.3f} | {blk("ce_p1",96,128):.3f} | {blk("gnorm_nat_part",0,128):.3f} / {blk("gnorm_fact_part",0,128):.3f}')
if REF:
    print('== ISO1 against job 1367b (PyTorch runs are not bit-reproducible): max abs difference of the 16 x 16 scores, per seed and exposure; matched binding new | 1367b')
    for s in SEEDS:
        o=load(f'{REF}/e59q_ISO1_s{s}.json');n=R[('ISO1',s)]
        if o and n:
            w0o=load(f'{REF}/cband_W0_s{s}.json');print(f'  s{s}: '+' '.join(f'e{e}:{np.abs(np.asarray(n["reads"][str(e)][CX])-np.asarray(o["reads"][str(e)][CX])).max():.3f}' for e in ES if str(e) in o['reads'])+(f' | e{LAST} binding {meas(n["reads"][str(LAST)][CX],W[s]["reads"][str(LAST)][CX],cf(s))["bind"]:.3f} | {meas(o["reads"][str(LAST)][CX],w0o["reads"][str(LAST)][CX],cf(s))["bind"]:.3f}' if w0o and str(LAST) in o['reads'] else ''))
