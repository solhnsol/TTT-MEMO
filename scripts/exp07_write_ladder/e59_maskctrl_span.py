"""P1 #12 random-mask control: how closely R-bg-token and R-bg-span can match the extra keys of P1s over P0s (Hans 12/16 19:19 KST "R-bg-span"; CPU only, no model; NEW file; implementation thread 12/16; feasibility, not an implementation).
Target (per query sentence of fact f in chunk k >= 8; all 32 facts): the extra keys of P1s over P0s = the own-fact sentence in each earlier chunk c = k-1..k-8 (one contiguous span of length L_c, centre m_c). Both random arms start from P0s (own earlier mentions stay visible) and add, in the SAME earlier chunk c:
  R-bg-token: L_c background tokens drawn at random within +-256 tokens of m_c (fallback: whole chunk);
  R-bg-span: ONE contiguous span of exactly L_c background-only tokens (inside one background run; separators between sentences count as background; no fact-sentence token), placed at random among the fitting positions whose centre is within +-D of m_c, D = 128, 256, 512, then the whole chunk; if no background run of length >= L_c exists in chunk c: fallback 2 spans (the two longest runs) -- counted.
Reported per arm: blocked-token count match (exact by construction), number of contiguous blocked segments per earlier chunk and their lengths (P1s: 1 segment of L_c), offset of the blocked centre from m_c, and the JS distance of the query-key distance histograms (64-token bins, all rows of the query sentence) between the arm and P1s's extra keys. Random keys random.Random(f'E59maskctrl|{arm}|{seed}|{k}|{fact}|{c}').
  python3 e59_maskctrl_span.py --seeds 231,...,238 [--out FILE]"""
import sys,os,json,collections,pathlib,random,math
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;seeds=[int(x) for x in g('--seeds','231').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def jsd(p,q):
    keys=set(p)|set(q);tp=sum(p.values());tq=sum(q.values());P={k:p.get(k,0)/tp for k in keys};Q={k:q.get(k,0)/tq for k in keys};M={k:(P[k]+Q[k])/2 for k in keys}
    kl=lambda X:sum(v*math.log2(v/M[k]) for k,v in X.items() if v>0);return math.sqrt(max(0,(kl(P)+kl(Q))/2))
def segs(pos):
    pos=sorted(pos);out=[];s=None
    for i,x in enumerate(pos):
        if s is None:s=x;prev=x
        elif x==prev+1:prev=x
        else:out.append(prev-s+1);s=x;prev=x
    if s is not None:out.append(prev-s+1)
    return out
import e55_run as R55,e57_syn_pass as SP,e59_u12 as U
AGG={a_:collections.defaultdict(list) for a_ in ('P1s','token','span')}
for s in seeds:
    U.install();enc,w,tf=R55.build(SP.synth_args(s,U.CELL),s,read_apps={16,32,64,128},arms=['NAT']);ch=w['chunks']
    bg=[];runs=[]
    for c in ch:
        m=np.ones(CH,bool)
        for x in c['sents']:m[int(x['start']):int(x['end'])]=False
        bg.append(m);r=[];st=None
        for i,v in enumerate(m):
            if v and st is None:st=i
            if not v and st is not None:r.append((st,i));st=None
        if st is not None:r.append((st,CH))
        runs.append(r)
    H={a_:collections.Counter() for a_ in ('P1s','token','span')};st=collections.Counter();off={'token':[],'span':[]};nseg={'P1s':[],'token':[],'span':[]};seglen={'P1s':[],'token':[],'span':[]}
    for k in range(8,128):
        for xq in ch[k]['sents']:
            f=int(xq['fact']);qa,qb=int(xq['start']),int(xq['end']);qrows=np.arange(qa,qb)+k*CH
            for c in range(k-NW,k):
                own=[x for x in ch[c]['sents'] if int(x['fact'])==f][0];a0,b0=int(own['start']),int(own['end']);Ln=b0-a0;mc=(a0+b0)/2
                keysP=np.arange(a0,b0)+c*CH
                rng=random.Random(f'E59maskctrl|token|{s}|{k}|{f}|{c}');cand=[i for i in range(max(0,int(mc)-256),min(CH,int(mc)+256)) if bg[c][i]]
                if len(cand)<Ln:cand=[i for i in range(CH) if bg[c][i]];st['token_fallback_chunk']+=1
                tok=sorted(rng.sample(cand,Ln));keysT=np.asarray(tok)+c*CH
                rng=random.Random(f'E59maskctrl|span|{s}|{k}|{f}|{c}');fits=[(st_,st_+Ln) for (ra,rb) in runs[c] for st_ in range(ra,rb-Ln+1)];chosen=None
                for D in (128,256,512,CH):
                    near=[x for x in fits if abs((x[0]+x[1])/2-mc)<=D]
                    if near:chosen=[rng.choice(near)];st[f'span_D{D}']+=1;break
                if chosen is None:
                    rr=sorted(runs[c],key=lambda x:x[1]-x[0],reverse=True);need=Ln;chosen=[]
                    for ra,rb in rr:
                        t=min(need,rb-ra);chosen.append((ra,ra+t));need-=t
                        if need==0:break
                    st['span_fallback_split']+=1
                sp=sorted(i for x in chosen for i in range(x[0],x[1]));keysS=np.asarray(sp)+c*CH
                for nm,keys in (('P1s',keysP),('token',keysT-c*CH),('span',np.asarray(sp))):
                    ks=keys if nm!='P1s' else keys-c*CH;sg=segs(ks.tolist());nseg[nm].append(len(sg));seglen[nm]+=sg
                for nm,keys in (('P1s',keysP),('token',keysT),('span',keysS)):
                    d=(qrows[:,None]-keys[None,:]).ravel();H[nm].update((d//64).tolist())
                off['token'].append(np.mean(tok)-mc);off['span'].append(np.mean(sp)-mc)
                st['n']+=1;assert len(keysT)==Ln and len(keysS)==Ln and not set(tok)&set(range(a0,b0)) and all(bg[c][i] for i in tok) and all(bg[c][i] for i in sp)
    for nm in ('token','span'):AGG[nm]['js'].append(jsd(H[nm],H['P1s']))
    pr(f'seed {s}: (query sentence, earlier chunk) pairs {st["n"]}; token arm fallback to the whole chunk {st["token_fallback_chunk"]}; span arm placed within +-128 {st["span_D128"]}, +-256 {st["span_D256"]}, +-512 {st["span_D512"]}, whole chunk {st["span_D1024"]}, split into 2+ spans {st["span_fallback_split"]}')
    for nm in ('P1s','token','span'):
        pr(f'  {nm:5s}: blocked tokens per earlier chunk = own sentence length (exact) | contiguous segments per earlier chunk mean {np.mean(nseg[nm]):.2f} (share with 1 segment {np.mean(np.asarray(nseg[nm])==1):.3f}) | segment length mean {np.mean(seglen[nm]):.1f} median {np.median(seglen[nm]):.0f}'+('' if nm=='P1s' else f' | centre offset from the own sentence mean {np.mean(off[nm]):+.1f}, mean |offset| {np.mean(np.abs(off[nm])):.1f}, p90 |offset| {np.percentile(np.abs(off[nm]),90):.0f} | JS distance of the query-key distance histogram (64-token bins) to P1s {AGG[nm]["js"][-1]:.4f}'))
pr(f'\nover seeds {seeds}: JS distance to P1s token {np.mean(AGG["token"]["js"]):.4f} [{min(AGG["token"]["js"]):.4f}-{max(AGG["token"]["js"]):.4f}], span {np.mean(AGG["span"]["js"]):.4f} [{min(AGG["span"]["js"]):.4f}-{max(AGG["span"]["js"]):.4f}] (0 = identical distance distributions)')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
