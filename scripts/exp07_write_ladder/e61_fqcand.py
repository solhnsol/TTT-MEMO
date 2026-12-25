"""E2E FictionalQA run of the job-1404 measurement (job 1406 'fqcand'; Hans 12/26 KST approval "1 -> 2 -> 3 -> Qwen 분해 -> Mistral 분해 순서로 진행 ... 3. E2E FictionalQA"; dataset generalisation of item 1; GPU; NEW file, no existing file is edited; implementation thread 12/26; EXPLORATORY, no threshold).
What runs: scripts/exp07_write_ladder/e61_viscand.py (job 1404, file on disk UNCHANGED) on the FictionalQA web-v2 worlds 211-218 through fq_e2e.install() (job 1380 wrapper, UNCHANGED): world / stream / answer positions / R1 items (own gold + 11 other world golds + 4 never-exposed control golds) of the FQ worlds; write arms W0 (NOTTT) / NAT / POWN / P0s / P1s / ISO1; the online natural reader with reads ORIG / OWN / OTHER / ALL at k = 7, 15, ..., 127 (weights right before each update); R1 at 1, 2, 4, 8, 16, 32, 64, 96, 128 inside the writes.
Changes applied to the e61_viscand source in THIS process only (each must match exactly once):
  (1) the candidate count is the world's fact count (FQ: 16 answers, all exposed in every chunk) instead of 32: 'lp=[[0.0]*32 for _ in ct]' -> one entry per candidate;
  (2) cand_table replaced (function below): the candidates of a read fact are the 16 world answers encoded with the leading-space rule that reproduces the GOLD answer tokens of the stream at that position (' '+answer, else the bare answer: in the FQ worlds the answer can follow '**', a newline or start the sentence); a position where neither rule reproduces the stream tokens (case variants such as 'LILLIAN ABBOTT', ~0.5 % of the answer positions on CPU) or whose candidates are not distinct and prefix-free is marked fits = False and left out (count stored and reported); place_table's first-token count uses the same rule.
Within-set uniform baseline = ln 16 = 2.773 (stream decomposition over the 16 FQ answers; NOT the R1 12-candidate decomposition). Sentences are all 'name_first' in FQ (the question names the fact, the answer comes after).
  python3 e61_fqcand.py --seed 211 --out O --arms NAT,P0s,P1s,POWN | --arms ISO1 | --arms NOTTT [--nch 128] [--every 8] [--cand-points 7,15,31,63,95,127]
  python3 e61_fqcand.py --selftest [--seeds 211,...]      CPU, no model: keeps exact on FQ chunks, candidate tables (16 distinct, prefix-free, gold = stream tokens), fits counts, request plan sizes"""
import sys,os,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fq_e2e as FE
PATCHES=[("lp=[[0.0]*32 for _ in ct]","lp=[[0.0]*len(e['cands']) for e in ct]")]
def load_viscand():
    src=open(HERE/'e61_viscand.py').read()
    for old,new in PATCHES:
        assert src.count(old)==1,('e61_viscand.py changed: patch point missing or not unique',old);src=src.replace(old,new)
    g={'__name__':'e61_viscand_fq','__file__':str(HERE/'e61_viscand.py')};exec(compile(src,str(HERE/'e61_viscand.py'),'exec'),g);return g
V=None
def enc_rule(tk,P,gold_toks,g):
    """the leading-space rule (' ' or '') whose encoding of answer g equals the stream tokens; None if neither"""
    for lead in (' ',''):
        cs=[tk.encode(lead+x,add_special_tokens=False).ids for x in P]
        if cs[g]==gold_toks:return lead,cs
    return None,[tk.encode(' '+x,add_special_tokens=False).ids for x in P]
def prefix_free(cs):
    return len({tuple(c) for c in cs})==len(cs) and not any(a is not b and tuple(b[:len(a)])==tuple(a) for a in cs for b in cs)
def cand_table(w,ids,tk,ap,k):
    P=[f['P'] for f in w['facts']];out=[];CH=V['CH']
    for d in ap[k]:
        if int(d['fact'])>=V['NREAD']:continue
        g=int(d['fact']);p0=int(d['place'][0]);gold=[int(t) for t in ids[k*CH+p0:k*CH+int(d['place'][-1])+1]];assert list(d['place'])==list(range(p0,p0+len(gold)))
        lead,cs=enc_rule(tk,P,gold,g);r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0])
        fits=bool(lead is not None and prefix_free(cs) and p0>=1 and p0+max(len(c) for c in cs)<=CH)
        out.append(dict(fact=g,p0=p0,cands=cs,gold=g,rank=int(r),order=d['order'],fits=fits,lead=lead))
    return out
def place_table(w,ids,tk,ap,k):
    P=[f['P'] for f in w['facts']];rows=[];CH=V['CH']
    for d in ap[k]:
        if int(d['fact'])>=V['NREAD']:continue
        g=int(d['fact']);gold=[int(t) for t in ids[k*CH+int(d['place'][0]):k*CH+int(d['place'][-1])+1]];lead,cs=enc_rule(tk,P,gold,g);first=gold[0];nf=sum(c[0]==first for c in cs)
        r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0])
        for j,t in enumerate(d['place']):rows.append(dict(ix=int(t-1),fact=g,j=j,ntok=len(d['place']),order=d['order'],rank=int(r),n_first=int(nf)))
    return rows
def setup():
    global V
    FE.install();V=load_viscand();V['cand_table']=cand_table;V['place_table']=place_table;return V
def selftest(seeds):
    setup();import e59_onlinenll as ON,e59_leak_probe as LP
    tk=LP.tk_load();CH,NW,WIN=V['CH'],V['NW'],V['WIN'];NF=[];FIT=[0,0]
    for seed in seeds:
        w,ids,sha,ap=ON.world(seed);ch=w['chunks'];assert len(w['facts'])==16 and len(ch)==128 and all(len(c['ids'])==CH for c in ch)
        MO=V['mask_objs'](ch,seed,lambda *x:None);keep_all=np.ones(WIN+CH,bool)
        for k in (7,15,63,127):
            K=V['keeps_for'](MO,k,keep_all);rows=np.zeros(CH,bool);sent={}
            for x in ch[k]['sents']:rows[int(x['start']):int(x['end'])]=True;sent[int(x['fact'])]=(int(x['start']),int(x['end']))
            for nm in ('OWN','OTHER','ALL'):assert (K[nm][~rows]==K['ORIG'][~rows]).all() and (K[nm][:,WIN:]==K['ORIG'][:,WIN:]).all(),('only sentence rows, only the window',nm)
            assert ((~K['ALL'])==((~K['OWN'])|(~K['OTHER']))).all(),'ALL = OWN or OTHER hidden'
            for f,(a,b) in sent.items():
                own=np.zeros(WIN,bool);oth=np.zeros(WIN,bool)
                for c in range(max(0,k-NW),k):
                    off=(c-k+NW)*CH
                    for x in ch[c]['sents']:(own if int(x['fact'])==f else oth)[off+int(x['start']):off+int(x['end'])]=True
                assert ((~K['OWN'][a,:WIN])==own).all() and ((~K['OTHER'][a,:WIN])==oth).all(),('hidden keys of a sentence row',seed,k,f)
        for k in range(7,128,8):
            T=place_table(w,ids,tk,ap,k);assert len({r['fact'] for r in T})==16 and all(0<=r['n_first']<=16 for r in T)
            ct=cand_table(w,ids,tk,ap,k);assert len(ct)==16
            for e in ct:
                FIT[0]+=e['fits'];FIT[1]+=1
                if e['fits']:assert len(e['cands'])==16 and prefix_free(e['cands']) and e['cands'][e['gold']]==[int(t) for t in ids[k*CH+e['p0']:k*CH+e['p0']+len(e['cands'][e['gold']])]]
            if k in (7,15,31,63,95,127):
                pl=V['cand_plan'](ct,ids[k*CH:(k+1)*CH]);NF.append(len([x for x in pl if x!=('BASE',)]));assert sum(len(v) for v in pl.values())==sum(len(c) for e in ct if e['fits'] for c in e['cands'])
        print(f'seed {seed}: keeps exact on FQ chunks 7 / 15 / 63 / 127; candidate tables at the 16 read points: fits {sum(e["fits"] for k in range(7,128,8) for e in cand_table(w,ids,tk,ap,k))}/256; modified forwards per candidate point and keep {NF[-6:]}',flush=True)
    print(f'e61_fqcand selftest ok: {len(seeds)} worlds, candidate positions that fit {FIT[0]}/{FIT[1]} ({FIT[0]/FIT[1]:.3f}), modified forwards per point and keep mean {np.mean(NF):.0f} max {max(NF)}',flush=True)
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT,P0s,P1s,POWN');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8);ap_.add_argument('--cand-points',default='7,15,31,63,95,127')
    ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--seeds',default='211,212,213,214,215,216,217,218');a=ap_.parse_args()
    if a.selftest:selftest([int(x) for x in a.seeds.split(',')])
    else:setup();V['run'](a)
