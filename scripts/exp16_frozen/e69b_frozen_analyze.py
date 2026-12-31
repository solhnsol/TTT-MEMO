"""Frozen-weight positive control analysis, version b (Hans 12/31 15:08 KST: primary comparison = within-model KV ON / OFF difference of top-1 and rank; sensitivity = summed log p vs token-length-normalised (mean log p per candidate token) scoring; Exact split by whether its source sentence (prefix text) lies in the DIRECTLY VISIBLE C2 text of the model (Llama / Qwen the 8 chunks, E2E chunks 121-127, Mistral the last 4096 tokens), paraphrase and R1 as before; record per model the token-length distribution of names and candidates, the token-prefix overlap between candidates, and the per-fact exposure count inside the real window; CPU; NEW file (e69_frozen_analyze.py of job 1431 unchanged); implementation thread 12/31; descriptive).
Inputs: the outputs of jobs 1430 (hf/<model>_<ds>_s<world>.json) and 1431 (e2e/e2e_<ds>_s<world>.json) + the prep (experiments/exp16_frozen/prep). The candidate token counts are recomputed with the SAME row construction as the runs (HF: e69_frozen_run.rows_for with the model tokenizer; E2E: stage2.item_ids with the llama3 tokenizer and the 1420 slot of each context), asserted against the stored row lengths where stored.
KV OFF = C0 (E2E: C0e, same row geometry as C1f / C2); KV ON = C1 (facts only, HF), C1f (facts in a 1024-token context, all models), C2 (last window). Per world (n 8 per dataset): top-1 and rank among the 12 exposed candidates, matched binding; paired ON - OFF [95 % t-CI] same-sign/8; both scorings.
  python3 e69b_frozen_analyze.py --hf D --e2e D --prep D [--out FILE] [--tables-only]"""
import sys,os,json,glob,re,collections
from pathlib import Path
import numpy as np
from scipy import stats
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,ROOT/'scripts/exp04_what_ttt_retains'):sys.path.insert(0,str(p))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
HF=g('--hf','experiments/exp16_frozen/hf');E2E=g('--e2e','experiments/exp16_frozen/e2e');PREP=g('--prep','experiments/exp16_frozen/prep');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
SEEDS={'bb':list(range(231,239)),'fq':list(range(211,219))}
def toks():
    import e69_frozen_run as R
    from tokenizers import Tokenizer
    T={m:R.Tok(R.snap(m),R.MODELS[m][1]) for m in ('llama','qwen','mistral')}
    T['e2e']=T['llama'];return R,T
def cand_len_hf(R,tok,J):
    rows,_=R.rows_for(tok,J);return np.asarray([b-a_ for _,a_,b in rows]).reshape(len(J['queries']),16),np.asarray([len(r) for r,_,_ in rows])
def cand_len_e2e(tok,J,slot):
    import importlib.util
    spec=importlib.util.spec_from_file_location('stage2_lite',str(ROOT/'scripts/exp04_what_ttt_retains/stage2.py'))
    out=[]
    for q in J['queries']:
        for c in J['cands'][q['fact']]:
            c_=c if q.get('lead',' ')==' ' else c.lstrip();text='\n\n'+q['prefix']+c_;e=tok.t.encode(text,add_special_tokens=False);aa=len('\n\n'+q['prefix'])
            pos=[i for i,(s,t) in enumerate(e.offsets) if t>aa and s<len(text)];out.append(len(pos))
    return np.asarray(out).reshape(len(J['queries']),16)
def names_bb(J):
    out={}
    for q in J['queries']:
        if q['fmt']=='R1' and q.get('frame_text'):
            pat=re.escape(q['frame_text']).replace(re.escape('{X}'),'(.+?)');m=re.fullmatch(pat,q['prefix'])
            if m:out[q['fact']]=m.group(1)
    return [out[f] for f in sorted(out)]
def lcp(x,y):
    n=0
    for u,v in zip(x,y):
        if u!=v:break
        n+=1
    return n
def tables(R,T):
    pr('==== A. Tokenisation of names and candidates per model (the E2E world text; candidates as scored: leading space as in the rows)')
    for ds in ('bb','fq'):
        for m in ('llama','qwen','mistral'):
            tok=T[m];nl=[];cl=[];first=[];lc=[]
            for s in SEEDS[ds]:
                J=json.load(open(f'{PREP}/{ds}_s{s}.json'))
                if ds=='bb':nl+= [len(tok.enc(' '+x)) for x in names_bb(J)]
                for f in range(16):
                    ids=[tok.enc(c) for c in J['cands'][f]];cl+=[len(x) for x in ids]
                    pairs=[(i,j) for i in range(16) for j in range(i+1,16)];first.append(np.mean([ids[i][0]==ids[j][0] for i,j in pairs]));lc.append(np.mean([lcp(ids[i],ids[j]) for i,j in pairs]))
                    gold=ids[0];first.append(None) if False else None
            dist=lambda v:dict(sorted(collections.Counter(v).items()))
            pr(f'  {ds} {m:8s}: '+(f'names (read facts, " "+name) token lengths {dist(nl)} mean {np.mean(nl):.2f} | ' if nl else '')+f'candidates token lengths {dist(cl)} mean {np.mean(cl):.2f} | candidate pairs sharing the first token {np.mean(first):.3f} | mean common token prefix {np.mean(lc):.3f} tokens (per candidate set of 16, 8 worlds)')
    pr('==== B. Exposure inside the real context per fact (prep annotations; identical for all models: text-level)')
    for ds in ('bb','fq'):
        per=[];src=[];n_ex=0
        for s in SEEDS[ds]:
            J=json.load(open(f'{PREP}/{ds}_s{s}.json'));d={}
            for q in J['queries']:d[q['fact']]=q['ann']['c2_fact_sentences']
            per+=list(d.values());ex=[q for q in J['queries'] if q['fmt']=='EX'];n_ex+=len(ex);src+=[bool(q['ann']['c2_exact_source_in_window']) for q in ex]
        vis=collections.defaultdict(list)
        for s in SEEDS[ds]:
            J=json.load(open(f'{PREP}/{ds}_s{s}.json'));C=J['contexts']['C2'];full=C['text'];e2e=T['llama'].t.decode(C['ids_llama3'][1024:])
            em=T['mistral'].t.encode(full,add_special_tokens=False);st=em.offsets[max(0,len(em.ids)-4096)][0];mis=full[st:]
            for f in range(16):
                gd=J['gold'][f];vis['full C2 (Llama / Qwen)'].append(full.count(gd));vis['E2E visible (chunks 121-127)'].append(e2e.count(gd));vis['Mistral direct window (last 4096 Mistral tokens)'].append(mis.count(gd))
        pr(f'  {ds}: occurrences of the gold string per fact in the directly visible context: '+'; '.join(f'{k} {dict(sorted(collections.Counter(v).items()))} mean {np.mean(v):.2f}' for k,v in vis.items()))
        pr(f'  {ds}: sentences of the fact inside C2 (last 8 chunks) per fact: {dict(sorted(collections.Counter(per).items()))} (C1 / C1f: exactly 1 per fact); Exact source sentence inside C2: {sum(src)}/{n_ex}; HF Mistral sees only the last 4096 context tokens directly (sliding window), E2E the last 7168 (first chunk hidden)')
def load(ds,m,s):
    p=f'{E2E}/e2e_{ds}_s{s}.json' if m=='e2e' else f'{HF}/{m}_{ds}_s{s}.json'
    return json.load(open(p)) if os.path.exists(p) else None
def bind(M,cf):
    v=[]
    for p in range(16):
        if not np.isfinite(M[p,0]):continue
        o=[M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12] and np.isfinite(M[q,0])]
        if o:v.append(M[p,0]-np.mean(o))
    return float(np.mean(v)) if v else np.nan
def fm_preds(ds):
    d={'R1':lambda q:q['fmt']=='R1'}
    if ds=='bb':d.update({'R1 frame 0':lambda q:q['fmt']=='R1' and q['frame']==0,'R1 frame 1':lambda q:q['fmt']=='R1' and q['frame']==1,'R1 frame 2':lambda q:q['fmt']=='R1' and q['frame']==2})
    d.update({'EX source visible':lambda q:q['fmt']=='EX' and q['_vis'],'EX source not visible':lambda q:q['fmt']=='EX' and not q['_vis'],'EX all':lambda q:q['fmt']=='EX'})
    d['PN' if ds=='bb' else 'PA']=(lambda q:q['fmt']=='PN') if ds=='bb' else (lambda q:q['fmt']=='PA')
    return d
def meas(S,qs,cf,pred):
    idx=[[i for i,q in enumerate(qs) if q['fact']==p and pred(q)] for p in range(16)];rows=[i for x in idx for i in x]
    if not rows:return None
    Sb=np.full((16,16),np.nan)
    for p in range(16):
        if idx[p]:Sb[p]=S[idx[p]].mean(0)
    return dict(top1=float(np.mean([S[i,:12].argmax()==0 for i in rows])),rank=float(np.mean([1+(S[i,1:12]>S[i,0]).sum() for i in rows])),bind=bind(Sb,cf),n=len(rows))
def main():
    R,T=toks();tables(R,T);VIS={}
    if '--tables-only' in a:return
    import importlib
    pr('\n==== C. KV ON vs OFF within each model (primary: top-1 and rank among the 12 exposed; chance top-1 1/12, rank 6.5); scoring SUM = summed log p of the candidate tokens, MEAN = summed log p / candidate token count (sensitivity); world units n 8')
    for ds in ('bb','fq'):
        for m in ('e2e','llama','qwen','mistral'):
            Js={s:load(ds,m,s) for s in SEEDS[ds]};Js={s:J for s,J in Js.items() if J}
            if not Js:pr(f'\n## {m} x {ds}: no output');continue
            OFF='C0e' if m=='e2e' else 'C0';ON=[c for c in (('C1f','C2') if m=='e2e' else ('C1','C1f','C2'))]
            NL={}
            for s,J in Js.items():
                P=json.load(open(f'{PREP}/{ds}_s{s}.json'));keep=[q['prefix'] for q in J['queries']];P['queries']=[q for q in P['queries'] if q['prefix'] in set(keep)];assert [q['prefix'] for q in P['queries']]==keep,(m,ds,s)
                C=P['contexts']['C2'];full=C['text']
                if m=='e2e':vt=T['llama'].t.decode(C['ids_llama3'][1024:])
                elif m=='mistral':em=T['mistral'].t.encode(full,add_special_tokens=False);vt=full[em.offsets[max(0,len(em.ids)-4096)][0]:]
                else:vt=full
                for q in J['queries']:q['_vis']=q['fmt']=='EX' and q['prefix'].strip() in vt
                VIS.setdefault((m,ds),[]).extend([q['_vis'] for q in J['queries'] if q['fmt']=='EX'])
                if m=='e2e':NL[s]=cand_len_e2e(T['e2e'],P,None)
                else:
                    nl,rl=cand_len_hf(R,T[m],P);NL[s]=nl
                    if 'row_tokens' in J:assert list(rl)==J['row_tokens'],('row lengths differ from the run',m,ds,s)
            pr(f'\n## {m} x {"BindBench" if ds=="bb" else "FictionalQA"}: worlds {sorted(Js)}; OFF = {OFF}; ON = {ON}; candidate tokens mean {np.mean([NL[s].mean() for s in Js]):.2f}; Exact queries whose source prefix is in the directly visible C2 text of this model {sum(VIS[(m,ds)])}/{len(VIS[(m,ds)])}')
            for fm,pred in fm_preds(ds).items():
                for sc in ('SUM','MEAN'):
                    V={}
                    for c in [OFF]+ON:
                        V[c]=[]
                        for s,J in Js.items():
                            if c not in J['scores']:V[c].append(None);continue
                            S=np.asarray(J['scores'][c],float);S=S/NL[s] if sc=='MEAN' else S;V[c].append(meas(S,J['queries'],J['cand_fact'],pred))
                    if all(x is None for x in V[OFF]):continue
                    n=np.mean([x['n'] for x in V[OFF] if x])
                    line=f'  {fm:24s} {sc:4s} (rows/world {n:.0f}) OFF top-1 {ci([x["top1"] for x in V[OFF] if x])} rank {ci([x["rank"] for x in V[OFF] if x])}'
                    pr(line)
                    for c in ON:
                        pp=[(x,y) for x,y in zip(V[c],V[OFF]) if x and y]
                        if pp:pr(f'      {c:3s}: top-1 {ci([x["top1"] for x,_ in pp])} rank {ci([x["rank"] for x,_ in pp])} | ON-OFF top-1 {ci([x["top1"]-y["top1"] for x,y in pp])} rank {ci([x["rank"]-y["rank"] for x,y in pp])} binding {ci([x["bind"]-y["bind"] for x,y in pp])}')
if __name__=='__main__':
    main()
    if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
