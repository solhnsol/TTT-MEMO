"""P1 #12 random-mask control: feasibility numbers (E59 [S1216-MASKCTRL] draft; CPU only, no model; NEW file; implementation thread 12/16; not an implementation). For the U12 stream of a seed: the keys that P1s (C0 = SAME_U1U2) hides and P0s (SAMEVIS = OTHERONLY) does not = the EARLIER-CHUNK sentences of the query's own fact inside the 8-chunk window (sentence rows only; e59_u12.SetHideUV.hidden_keys). Per query sentence: number of such keys, their chunk distance, offset inside the chunk, contiguity; the background (non-sentence) tokens available in the same earlier chunk, near the same offset (+-64 / +-128 / +-256), and the run lengths of background tokens.
  python3 e59_maskctrl_feas.py --seeds 231,232 [--out FILE]"""
import sys,os,json,collections,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;seeds=[int(x) for x in g('--seeds','231').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
import e55_run as R55,e57_syn_pass as SP,e59_u12 as U
for s in seeds:
    U.install();enc,w,tf=R55.build(SP.synth_args(s,U.CELL),s,read_apps={16,32,64,128},arms=['NAT']);ch=w['chunks']
    bgmask=[];runs=[]
    for c in ch:
        m=np.ones(CH,bool)
        for x in c['sents']:m[int(x['start']):int(x['end'])]=False
        bgmask.append(m);r=0
        for v in m:
            if v:r+=1
            elif r:runs.append(r);r=0
        if r:runs.append(r)
    uvC=U.uv_for('SAME_U1U2',ch,lambda *x:None);own_n=[];dist=[];avail={64:[],128:[],256:[],1024:[]};short=collections.Counter();tot_q=0
    for k in range(8,128):
        for xq in ch[k]['sents']:
            f=int(xq['fact']);tot_q+=1;n=0
            for c in range(k-NW,k):
                for x in ch[c]['sents']:
                    if int(x['fact'])!=f:continue
                    a0,b0=int(x['start']),int(x['end']);n+=b0-a0;dist.append(k-c)
                    for wdt in (64,128,256,1024):
                        lo=max(0,(a0+b0)//2-wdt);hi=min(CH,(a0+b0)//2+wdt);av=int(bgmask[c][lo:hi].sum());avail[wdt].append(av)
                        if av<b0-a0:short[wdt]+=1
            own_n.append(n)
    on=np.array(own_n);pr(f'seed {s}: query sentences (chunks 8..127, 32 facts) {tot_q}; keys hidden by P1s and not by P0s per query sentence (own fact, earlier chunks of the window): mean {on.mean():.1f}, min {on.min()}, max {on.max()} (one own sentence per earlier chunk, chunk distances 1..8: {dict(sorted(collections.Counter(dist).items()))})')
    pr(f'  background tokens per chunk: mean {np.mean([m.sum() for m in bgmask]):.1f} (min {min(m.sum() for m in bgmask)}); background runs (contiguous) mean length {np.mean(runs):.1f}, median {np.median(runs):.0f}, max {max(runs)} -> a contiguous background span as long as an own sentence ({np.mean([int(x["end"])-int(x["start"]) for c in ch for x in c["sents"]]):.1f} tokens) exists in {np.mean([r>=20 for r in runs]):.2f} of the runs')
    pr('  background tokens available in the same earlier chunk around the own sentence centre: '+'; '.join(f'+-{wd}: mean {np.mean(avail[wd]):.1f}, own sentences with fewer background tokens than needed {short[wd]} of {len(avail[wd])}' for wd in (64,128,256,1024)))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
