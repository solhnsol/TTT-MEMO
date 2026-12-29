"""Tables for the integration thread (Hans 12/30 07:06 KST "추가 GPU 실험 없이 다음 결과를 정리"; coordinator items 1-4; CPU only, stored scores; NEW file; implementation thread 12/30).
 1. E2E 1420 / 1420b (seeds 231-238, e128, contexts H / N): per format absolute values for W0 / NAT / ISO1 and ISO1 - NAT seed-paired (mean [95 % t-CI] same-sign/n): matched binding (W0-corrected; W0 row = absolute), familiarity, top-1 and rank over the 12 exposed, answer NLL, within-set NLL. Formats: R1 own frame, R1 (mean of the 3 frame slots), R1 q0 / q1 / q2, EX, PO, PN, R1O, OCC.
 2. Stream statistics of the long streams (E2E 1420 BindBench U12; native 1412 / 1413 / 1416 / 1423).
 3. Positive control 1418 / 1419: mean stream tokens by fact count x repetitions, worlds.
 4. Stored vs re-evaluated scores (own-frame R1 rows), per model / read: max and median |diff| and the effect on matched binding / familiarity / top-1.
  python3 e66_tables.py --out FILE"""
import sys,os,json,random,collections,pathlib
import numpy as np
from scipy import stats
ROOT=pathlib.Path(__file__).resolve().parents[2];E=ROOT/'experiments'
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '-'
    m=v.mean()
    if n<2:return f'{m:.3f}'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:.3f} [{m-h:.3f},{m+h:.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact(S,W,cf):
    S=np.asarray(S,float);W=np.asarray(W,float);C=S[:,:12];d=S-W
    def bind(M):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
    return dict(bind=bind(d),bind_abs=bind(S),fam=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean()),answer=float((-S[:,0]).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()))
def slots(qs):
    sl=collections.defaultdict(dict)
    for i,q in enumerate(qs):
        k=q['fmt'];idx=sorted(j for j,x in enumerate(qs) if x['fact']==q['fact'] and x['fmt']==k).index(i) if k in ('EX','CF') else q['frame']
        sl[(k,idx)][q['fact']]=i
        if k=='R1':sl[(f'R1q{q["frame"]}',0)][q['fact']]=i
        if k=='R1' and q.get('own'):sl[('R1own',0)][q['fact']]=i
    return sl
# ---------------- 1
pr('#### 1. E2E 3B x BindBench U12, e128 saved weights (1420 base + 1420b aux), seeds 231-238; context H = BOS + 8192 SQuAD (first 1024 hidden from the rows), N = no background; 16 read facts x 16 stored R1 candidates (12 exposed + 4 never) in every format. bind = matched binding W0-corrected (W0 row: absolute matched binding), fam = familiarity (exposed - never, vs W0), top1 / rank over the 12 exposed (chance top-1 1/12), answer = gold NLL, within = within-set NLL over the 12 exposed. Mean over seeds [95 % t-CI] same-sign/8.')
P0=E/'exp14_fmtcross/p0';V=collections.defaultdict(dict)
for s in range(231,239):
    for st in ('base','aux'):
        p=P0/f'fmtcross_{st}_s{s}.json'
        if not p.exists():continue
        J=json.load(open(p));cf=J['cand_fact'];sl=slots(J['queries'])
        for arm in ('W0','NAT','ISO1'):
            for ctx in ('H','N'):
                M=np.asarray(J['scores'][arm][ctx]);W=np.asarray(J['scores']['W0'][ctx]);by=collections.defaultdict(list)
                for (fm,_),ix in sl.items():
                    if len(ix)==16:by[fm].append(perfact(M[[ix[f] for f in range(16)]],W[[ix[f] for f in range(16)]],cf))
                for fm,lst in by.items():V[(arm,ctx,fm)][s]={k:float(np.mean([x[k] for x in lst])) for k in lst[0]}
FM=[('R1own','R1 own frame (= stored R1 item)'),('R1','R1, mean of the 3 frames'),('R1q0','R1 q0 "had grown up ... the town of" (not stated in training)'),('R1q1','R1 q1 "called home ... the village of" (trained "who lived in")'),('R1q2','R1 q2 "the birthplace of ... the settlement of" (trained "a native of")'),('EX','Exact (4 name-first training prefixes)'),('PO','same relation + occupation (4 frames)'),('PN','same relation - occupation (4 matched frames)'),('R1O','R1 frames + occupation'),('OCC','occupation only, no name (2 frames)')]
K=['bind','fam','top1','rank','answer','within']
for ctx in ('H','N'):
    pr(f'\n-- context {ctx} ({"R1 background" if ctx=="H" else "no background"})')
    for fm,nm in FM:
        pr(f'  {fm:6s} {nm}')
        for arm in ('W0','NAT','ISO1'):
            d=V.get((arm,ctx,fm),{})
            if not d:continue
            pr(f'     {arm:4s}: '+' | '.join(f'{k} {ci([d[s]["bind_abs" if (k=="bind" and arm=="W0") else k] for s in d])}' for k in K if not (arm=='W0' and k=='fam')))
        A=V.get(('ISO1',ctx,fm),{});B=V.get(('NAT',ctx,fm),{});ss=[s for s in A if s in B]
        if ss:pr('     ISO1-NAT: '+' | '.join(f'{k} {ci([A[s][k]-B[s][k] for s in ss])}' for k in K))
# ---------------- 2
pr('\n#### 2. Long-stream statistics (from the data files; E2E world rebuilt for seed 231 on the CPU)')
try:
    for p in (ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U
    U.install();enc,w,tf=R55.build(SP.synth_args(231,U.CELL),231,read_apps={1,2,4,8,16,32,64,128},arms=['NAT']);ch=w['chunks'];CHe=len(ch[0]['ids']);ft=[sum(int(x['end'])-int(x['start']) for x in c['sents']) for c in ch]
    pr(f'  E2E 3B (1420; NAT / ISO1 written by the original runs): BOS + {len(ch)} chunks x {CHe} tokens = {len(ch)*CHe} tokens; update unit = one {CHe}-token chunk (TTT-E2E inner step per chunk) -> {len(ch)} updates (NAT: every chunk; ISO1 / P0s / P1s: masked variants, same chunks); facts in the stream {len(w["facts"])} (16 read + 16 extra), read facts 16, exposures per fact {len(ch)} (one sentence per fact per chunk, 128 distinct frames per fact); fact-sentence tokens per chunk mean {np.mean(ft):.0f} ({np.mean(ft)/CHe:.1%}), background = Books paragraphs (narrative pool of 4 books, ~{CHe-np.mean(ft):.0f} tokens per chunk, {(CHe-np.mean(ft))*len(ch)/1000:.0f}K in total); tokenizer llama3. Read contexts here: H = neutral SQuAD 8192 (stream out of the window), N = none.')
except Exception as e:pr(f'  E2E world rebuild failed: {e!r}')
for tok,models in (('tttlin','TTT-Linear 1.3B (1412; 1423b pending) and TTT-MLP 1.3B (1416, 1423)'),('e2ttt','E2-TTT MLP 1.3B (1413; 1423c pending)')):
    m=json.load(open(E/f'exp13_native_ttt/data/{tok}_s231.json'));CH=m['chunk'];n=m['n_chunks'];T=n*CH
    unit='16-token mini-batch (inner step per mini-batch) -> '+str(T//16)+' updates' if tok=='tttlin' else '512-token TTT chunk (closed-form update with momentum + decay per chunk) -> '+str(T//512)+' updates'
    pr(f'  {models}: BOS + {n} chunks x {CH} tokens = {T} tokens; update unit = {unit}; facts in the stream 32 (16 read + 16 extra), read facts 16, exposures per fact {n}; fact-sentence share {m["fact_share"]:.1%} (~{m["fact_share"]*CH:.0f} tokens per chunk), background = Books paragraphs of the same generator (~{(1-m["fact_share"])*T/1000:.0f}K tokens); tokenizer {"Llama-2" if tok=="tttlin" else "Mistral"} vocabulary; delayed read DEL8192 = 8192 neutral SQuAD tokens streamed natively after e128 (fact-only stream: {sum(m["factonly_len"])} tokens).')
# ---------------- 3
pr('\n#### 3. Positive control (1418: n x R = 1 / 8 repetitions; 1419: E2-TTT, R_w repetitions so that >= 8 repetitions fall in the written 512-token chunks); facts only, no background, read right after the last exposure; worlds 231 and 232; stream tokens incl. BOS (mean over streams)')
for f_,tag in (('pc_tttlin','1418 TTT-Linear (Llama-2 tokens; TTT-MLP identical streams)'),('pc_e2ttt','1418 E2-TTT (Mistral tokens)'),('pc_supp_e2ttt','1419 E2-TTT supplementary')):
    D=collections.defaultdict(list);worlds=[]
    for wld in (231,232):
        p=E/f'exp13_native_ttt/pc/{f_}_s{wld}.json'
        if not p.exists():continue
        worlds.append(wld)
        for s in json.load(open(p))['streams']:D[(s['n'],s['reps'] if f_!='pc_supp_e2ttt' else 'R_w')].append((s['stream_len'],s['reps']))
    pr(f'  {tag}, worlds {worlds}: '+'; '.join(f'n {n} R {r}: {np.mean([x[0] for x in v]):.0f} tokens'+(f' (R_w {min(x[1] for x in v)}-{max(x[1] for x in v)})' if r=='R_w' else '')+f' ({len(v)} streams)' for (n,r),v in sorted(D.items(),key=lambda t:(t[0][0],str(t[0][1])))))
# ---------------- 4
pr('\n#### 4. Stored vs re-evaluated scores, own-frame R1 rows (16 facts x 16 candidates per seed); max / median |diff| over the 256 x seeds values; effect on matched binding / familiarity / top-1 (per-seed values, mean over seeds)')
def eff(S,R,W,cf):
    a=perfact(S,W,cf);b=perfact(R,W,cf);return a,b
for model,fn,main in (('TTT-MLP 1423 vs 1416','tttmlp','tttmlp_main'),):
    for rd,key in (('W0',None),('IMM e128','IMM'),('DEL8192 e128','DEL8192')):
        D=[];A=[];B=[]
        for s in range(231,235):
            p=E/f'exp13_native_ttt/fmt_final/fmt_{fn}_s{s}.json'
            if not p.exists():continue
            J=json.load(open(p));st=json.load(open(E/f'exp13_native_ttt/{main}/{fn}_bind_s{s}.json'));qs=J['queries'];own=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1' and q['own']],key=lambda i:qs[i]['fact'])
            R=np.asarray(J['scores'][key or 'W0'])[own];S=np.asarray(st['W0'] if key is None else st['streams']['u12']['128'][key]);W=np.asarray(st['W0']);D.append(np.abs(R-S).ravel());a_,b_=eff(S,R,W,J['cand_fact']);A.append(a_);B.append(b_)
        if D:d=np.concatenate(D);pr(f'  {model} {rd}: max {d.max():.4g} median {np.median(d):.4g}; binding stored {np.mean([x["bind"] for x in A]):.4f} new {np.mean([x["bind"] for x in B]):.4f}; familiarity stored {np.mean([x["fam"] for x in A]):.4f} new {np.mean([x["fam"] for x in B]):.4f}; top-1 stored {np.mean([x["top1"] for x in A]):.4f} new {np.mean([x["top1"] for x in B]):.4f}')
D={k:[] for k in ('orig','H','N')};BB=collections.defaultdict(list)
for s in range(231,239):
    p=P0/f'fmtcross_base_s{s}.json'
    if not p.exists():continue
    J=json.load(open(p));qs=J['queries'];own=sorted([i for i,q in enumerate(qs) if q['fmt']=='R1' and q['own']],key=lambda i:qs[i]['fact']);cf=J['cand_fact']
    for arm in ('NAT','ISO1'):
        src=J['sources'][arm];sj=json.load(open(src['json']));stored_dS=np.asarray(sj['arms'][arm]['reads']['128']['dS1']);W0s=np.asarray(sj['W0_R1']);storedS=W0s+stored_dS
        orig=np.asarray(J['r1orig'][arm]);D['orig'].append(np.abs(orig-storedS).ravel())
        for ctx in ('H','N'):
            R=np.asarray(J['scores'][arm][ctx])[own];Wn=np.asarray(J['scores']['W0'][ctx])[own];D[ctx].append(np.abs(R-storedS).ravel())
            BB[(arm,ctx)].append((perfact(storedS,W0s,cf),perfact(R,Wn,cf)))
        BB[(arm,'orig')].append((perfact(storedS,W0s,cf),perfact(orig,np.asarray(J['r1orig']['W0']),cf)))
d=np.concatenate(D['orig']);pr(f'  E2E 1420 R1orig (unchanged packing.Packed.r1, same geometry) vs stored NAT / ISO1 e128 R1 (W0_R1 + dS1), 16 (seed, arm): max {d.max():.3g} median {np.median(d):.3g} -> identical scoring')
for ctx in ('H','N'):
    d=np.concatenate(D[ctx]);pr(f'  E2E 1420 context {ctx} (new read, different context geometry: {"first 1024 context tokens hidden from every row" if ctx=="H" else "no background"}) vs stored R1, own-frame rows NAT + ISO1: max {d.max():.3f} median {np.median(d):.3f} (row-score difference from the context, not a reproduction test)')
for arm in ('NAT','ISO1'):
    for ctx in ('orig','H','N'):
        v=BB[(arm,ctx)];pr(f'    {arm} {ctx:4s}: binding stored {np.mean([x[0]["bind"] for x in v]):.3f} new {np.mean([x[1]["bind"] for x in v]):.3f} | familiarity stored {np.mean([x[0]["fam"] for x in v]):.3f} new {np.mean([x[1]["fam"] for x in v]):.3f} | top-1 stored {np.mean([x[0]["top1"] for x in v]):.3f} new {np.mean([x[1]["top1"] for x in v]):.3f}')
pr('  TTT-Linear 1423 (check stopped at seed 231): W0 max 0 (exact); IMM e128 max 0.0742 (log line); the run stopped at the assertion before writing scores, so the median and the binding / familiarity effect are NOT available from stored scores; inner-state W1 norm stored vs new: e32 30.0408 vs 30.0507, e64 39.2636 vs 39.2737, e128 49.9450 vs 49.9477 (states saved, experiments/exp13_native_ttt/fmt_final/states/tttlin_s231). Difference in the code path: the new state call was Runner.state(BOS + stream, P), 1412 used Runner.state(BOS + stream + background, P) (lr 0 after P); 1423b repeats with the 1412 call (and, if it fails again, measures the run-to-run difference).')
pr('  E2-TTT 1423 (check stopped at seed 231): W0 own-frame R1 max 0.1501 (log line), KV-kept decode check passed (median 0.0462, max 0.1361); stopped before writing scores: no median / binding effect available. Difference in the code path: bf16 rows scored in batches of 64 padded to the batch maximum; 1413 scored the 256 own rows in item order (4 batches, padded length 23 each), 1423 the 7168 rows of all formats (own rows among other formats, padded lengths up to 26-28); 1423c checks the own rows in the exact 1413 layout (verified on the CPU: same rows, spans, batches, padded lengths) and scores all formats with a fixed padded length 64.')
pr('  Scoring differences vs the stored runs: candidates = identical (the stored R1 16 candidates, same token ids; own-frame R1 rows token-identical, asserted); score = summed log p of the candidate tokens in both; E2E: fp32 highest precision as stored, packed rows (pack_rows, 1024-token chunks, GP 2), context H adds the hidden first chunk (uniform visibility), N has no context; TTT-Linear / TTT-MLP: fp32 JAX, fixed row length 64 and batch 64 in both (row scores independent of batch companions: TTT-MLP exact); E2-TTT: bf16 PyTorch, padded-batch dependence (see above).')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
