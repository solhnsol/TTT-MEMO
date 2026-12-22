"""Place-token split of the visible / hidden answer NLL 2 x 2 (follow-up of e59_visnll_2x2.py; coordinator 12/22 KST, Hans: read / CPU only, no GPU; NEW file; implementation thread 12/22; descriptive, no threshold).
e59_visnll_2x2.py averages over the place TOKENS (each U12 place = 2 tokens), i.e. it is a per-token mean; the sum over the 2 tokens = 2 x that value.
Here, per place token (first / second) and per place (sum of the 2 tokens), split by sentence order ('name_first': the name comes before the place, so the name-place relation can be used; 'place_first': the place comes first), for
  (A) job 1348 kvmulti diag (weights before the write of chunk k = 7, 15, ..., 127; P0s / P1s; SAMEVIS keep = own earlier mentions visible, C0 keep = hidden) and
  (B) job 1358b xstep place_nll_Wt (W_t, t = 32 / 64 / 96, chunks t..t+7, and W0 at t = 0, chunks 0..7),
next to "place frequency only" baselines from the U12 world itself (32 facts, 32 distinct places, every fact = every place exactly once per chunk):
  U32   uniform over the 32 places: place NLL ln 32; per token: first = -ln(n_first / 32) with n_first = number of the 32 places whose first token (as written at that position) is this one, second = ln n_first (the second token uniform among the places sharing the first);
  Urem  uniform over the places NOT yet used earlier in the same chunk (a model that knows each place occurs once per chunk): place NLL ln(32 - r), r = number of fact sentences before this one in the chunk.
Per seed: mean over chunks x facts; over seeds mean [95 % t-CI] same-sign count, median; differences cell - baseline seed-paired (< 0 = better than the frequency-only model).
  python3 e59_visnll_tok.py [--out FILE]      (builds the 8 U12 worlds on CPU, ~2 min each)"""
import sys,json,math,pathlib,itertools
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
from scipy import stats
D=ROOT/'experiments/exp07_write_ladder';SL=list(range(231,239));OUT=sys.argv[sys.argv.index('--out')+1] if '--out' in sys.argv else None;L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def st(v):
    v=np.asarray(v,float);n=len(v);m=v.mean();h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:8.4f} [{m-h:8.4f},{m+h:8.4f}] {int(max((v>0).sum(),(v<0).sum()))}/{n} med {np.median(v):8.4f}'
import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP
U.install();tk=LP.tk_load()
SKIP=[];REC=[]      # rows: seed, src, arm, keep, chunk, fact, order, nll1, nll2, base dict
for s in SL:
    enc,w,tf=R55.build(SP.synth_args(s,U.CELL),s,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0]);nch=len(ids)//1024;ap,miss,tot=LP.answer_positions(w,tk,nch);assert miss==0
    P=[f['P'] for f in w['facts']];assert len(P)==32 and len(set(P))==32,'32 distinct places'
    def base(k,d):
        first=int(ids[k*1024+d['place'][0]]);lead=d['place'][0]!=d['span'][0]
        firsts=[tk.encode((' ' if lead else '')+p,add_special_tokens=False).ids[0] for p in P];nf=sum(x==first for x in firsts);assert nf>=1
        r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0]);return dict(U32_1=-math.log(nf/32),U32_2=math.log(nf),U32=math.log(32),Urem=math.log(32-r))
    kv=json.load(open(D/f'kvmulti/kvmulti_s{s}.json'))['arms']
    for arm,vk,hk in (('P0s','nll_own','nll_other'),('P1s','nll_other','nll_own')):
        for key,dg in kv[arm]['diag'].items():
            k=int(key)-1;pos={}
            for d in ap[k]:
                if d['fact']<16:
                    for j,t in enumerate(d['place']):pos[t-1]=(d,j)
            assert sorted(pos)==list(dg['idx']),('diag index != place tokens',s,k)
            for keep,kk in (('visible',vk),('hidden',hk)):
                tmp={}
                for i,x in zip(dg['idx'],dg[kk]):d,j=pos[i];tmp.setdefault(d['fact'],[[None]*len(d['place']),d]);tmp[d['fact']][0][j]=x
                for f,(v,d) in tmp.items():REC.append(dict(seed=s,src='A',arm=arm,keep=keep,k=k,fact=f,order=d['order'],n1=v[0],n2=float(sum(v[1:])),ntok=len(v),**base(k,d)))
    xs=json.load(open(D/f'xstep/xstep_s{s}.json'))['states']
    for stn,arm in (('SAMEVIS','P0s'),('C0','P1s'),('W0','W0')):
        for t,rec in xs[stn].items():
            for e in rec['chunks']:
                k=int(e['k']);byf={d['fact']:d for d in ap[k]}
                for keep,kk in (('visible','SAMEVIS'),('hidden','C0')):
                    for f,v in e['place_nll_Wt'][kk].items():
                        d=byf[int(f)]
                        if len(v)!=len(d['place']):SKIP.append((s,stn,t,k,int(f),len(v)));continue
                        REC.append(dict(seed=s,src='B',t=int(t),arm=arm,keep=keep,k=k,fact=int(f),order=d['order'],n1=v[0],n2=float(sum(v[1:])),ntok=len(v),**base(k,d)))
    pr(f'seed {s}: world built, rows so far {len(REC)}')
def sv(src,arm,keep,order,field,ts=None):
    out=[]
    for s in SL:
        rows=[r for r in REC if r['seed']==s and r['src']==src and r['arm']==arm and r['keep']==keep and (order=='all' or r['order']==order) and (ts is None or r.get('t') in ts)]
        out.append(np.mean([(r['n1']+r['n2']) if field=='sum' else r[field] for r in rows]))
    return np.asarray(out)
pr('\nNLL units: e59_visnll_2x2.py = mean over place TOKENS (per-token); place NLL = sum of the 2 tokens. Baselines (place-frequency-only, from the world): U32 = ln 32 = 3.4657 per place (first-token part -ln(n_first/32), second ln n_first); Urem = ln(32 - r), r = earlier fact sentences in the chunk.')
for src,ts,lab in (('A',None,'(A) 1348 diag, chunks k+1 = 8..128 (16 points)'),('B',(32,64,96),'(B) 1358b W_t, t = 32 / 64 / 96')):
    for order in ('all','name_first','place_first'):
        pr(f'\n== {lab}; sentences: {order}  (seed mean [t-CI] same-sign med)')
        arms=('P0s','P1s')
        for field,fl in (('n1','first place token'),('n2','second place token'),('sum','place (sum of 2 tokens)')):
            pr(f'  -- {fl}')
            for a in arms:
                for kp in ('visible','hidden'):pr(f'    {a}/{kp:7s} {st(sv(src,a,kp,order,field,ts))}')
            b='U32_1' if field=='n1' else ('U32_2' if field=='n2' else 'U32');pr(f'    baseline U32 {st(sv(src,"P1s","hidden",order,b,ts))}'+(f' | Urem {st(sv(src,"P1s","hidden",order,"Urem",ts))}' if field=='sum' else ''))
        pr('  -- place NLL (sum) minus baselines, seed-paired (< 0 = better than frequency only)')
        for a in arms:
            for kp in ('visible','hidden'):
                x=sv(src,a,kp,order,'sum',ts);pr(f'    {a}/{kp:7s} - U32 {st(x-sv(src,a,kp,order,"U32",ts))} | - Urem {st(x-sv(src,a,kp,order,"Urem",ts))}')
        pr('  -- interaction (P0s gap - P1s gap, gap = hidden - visible) on the place sum: '+st((sv(src,'P0s','hidden',order,'sum',ts)-sv(src,'P0s','visible',order,'sum',ts))-(sv(src,'P1s','hidden',order,'sum',ts)-sv(src,'P1s','visible',order,'sum',ts))))
pr('\n== W0 (1358b t = 0, chunks 0..7: window of at most 7 earlier chunks; not comparable in exposure)')
for order in ('all','name_first','place_first'):
    for kp in ('visible','hidden'):
        pr(f'  {order:11s} W0/{kp:7s} first {st(sv("B","W0",kp,order,"n1",(0,)))} | second {st(sv("B","W0",kp,order,"n2",(0,)))} | sum {st(sv("B","W0",kp,order,"sum",(0,)))} | sum - U32 {st(sv("B","W0",kp,order,"sum",(0,))-sv("B","W0",kp,order,"U32",(0,)))}')
pr(f'\nplaces with 3 tokens (second token = sum of tokens 2..3): '+' '.join(f'{x}:{sum(1 for r in REC if r["src"]==x and r["ntok"]!=2)}/{sum(1 for r in REC if r["src"]==x)}' for x in 'AB'));pr(f'\n1358b place lists whose length differs from the place (skipped): {len(SKIP)} {SKIP[:6]}');pr('\nshare of name_first sentences among the read facts (A): '+' '.join(f'{s}:{np.mean([r["order"]=="name_first" for r in REC if r["seed"]==s and r["src"]=="A"]):.2f}' for s in SL))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
