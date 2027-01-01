"""[e71b, 01/01 implementation thread: e71_xmodel_fmt_analyze.py (failed at the end of job 1433b: KeyError dist_name, the e71 queries carry no token distances) COPIED with one addition: dist_name (tokens from the end of the name to the answer) and prefix_tokens are computed here from the query text with --tok (the run tokenizer, no special tokens), as e64_fmtcross.distances does; nothing else changed.]
Cross-model (Llama-3.2-3B / Mistral-7B retrain, e71_xmodel_fmt.py) BindBench format cross analysis = e68_qwen4b_fmt_analyze.py COPIED (NEW file, 12/31 implementation thread) with the inputs xfmt_s<seed>.json (arms W0 = W0S, NAT, POWN, P1s, ISO1; context out = the run R1 context); measures / contrasts unchanged (arm - NAT for POWN / P1s / ISO1, interaction vs R1 own).
Previous header: Qwen3-4B BindBench format cross analysis = e64_fmtcross_analyze.py COPIED (NEW file, 12/31 implementation thread; Hans 12/31 13:26 KST) with the inputs of e68_qwen4b_fmt.py (qwen4b_fmt_s<seed>.json, one context: out = BOS + 8192-token neutral tail, the stored R1 context) and the stored-R1 reproduction of e68; measures, contrasts and splits unchanged.
Original header (E2E):
Per seed, arm, context (H = R1 SQuAD context with the first chunk hidden, N = no background) and format (R1 own frame, R1 all 3 frames, EX, PO; aux PN, R1O, OCC): the frame SLOTS of a format (R1: 3 question frames, EX / PO / PN: 4, R1O: 3, OCC: 2) each give a 16 x 16 matrix (row = read fact, col 0 gold, 1..11 exposed others, 12..15 never exposed); the measures of e62_wsweep_reanalysis.perfact are computed per slot and averaged over slots and the 16 facts:
  matched binding (W0-corrected: d = S - W0 of the SAME query; also absolute = without W0), familiarity (vs W0), answer NLL, candidate-set NLL and within-set NLL over the 12 exposed candidates, top-1, rank (1..12); absolute values, the W0 value and the change vs W0.
Seed-paired contrasts (mean [95 % t-CI over seeds] same-sign/seeds): format differences within an arm, arm - NAT per format, the interaction (arm - NAT)[format] - (arm - NAT)[R1 own], context H - N per format.
Exact split (per query, W0-corrected gold advantage = d[gold] - mean d[11 exposed others], and top-1): occupation before the answer yes / no, tokens name -> answer 1-2 / 3-5 / 6+.
Occupation sharing (aux): per query gold advantage for facts whose occupation is unique among the 16 read facts vs shared.
  python3 e64_fmtcross_analyze.py --dir D[,D2,...] [--sets base|aux|all] [--seeds 231,...] [--out FILE]"""
import sys,json,os,random,collections
import numpy as np
from scipy import stats
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir');SETS=g('--sets','base');SEEDS=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
def ci(v):
    v=np.asarray([x for x in v if x is not None and np.isfinite(x)],float);n=len(v)
    if n==0:return '   -   '
    m=v.mean()
    if n<2:return f'{m:7.3f} (n 1)'
    h=stats.t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n);return f'{m:7.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((v>0).sum(),(v<0).sum()))}/{n}'
def cands12(s):
    out=[]
    for f in range(16):
        r=random.Random(f"kvpos2|{s}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);out.append([f]+oth[:11])
    return out
def lse(x,ax=-1):m=x.max(ax,keepdims=True);return (m+np.log(np.exp(x-m).sum(ax,keepdims=True))).squeeze(ax)
def perfact(S,W,cf):
    S=np.asarray(S,float);W=np.asarray(W,float);C=S[:,:12];d=S-W
    def bind(M):return float(np.mean([M[p,0]-np.mean([M[q,cf[q].index(p)] for q in range(16) if q!=p and p in cf[q][1:12]]) for p in range(16)]))
    return dict(bind=bind(d),bind_abs=bind(S),fam=float((d[:,1:12].mean(1)-d[:,12:16].mean(1)).mean()),answer=float((-S[:,0]).mean()),set=float((-lse(C)).mean()),within=float((lse(C)-S[:,0]).mean()),top1=float((C.argmax(1)==0).mean()),rank=float((1+(C[:,1:]>C[:,:1]).sum(1)).mean()))
import re as _re
from tokenizers import Tokenizer as _Tok
_TK=_Tok.from_file(g('--tok'))
def add_dist(qs):
    """name of each fact from its R1 queries (frame_text with {X}), then dist_name = tokens after the last occurrence of the name in the prefix"""
    enc=lambda t:len(_TK.encode(t,add_special_tokens=False).ids);names={}
    for q in qs:
        if q['fmt']=='R1' and '{X}' in q.get('frame_text',''):
            m=_re.fullmatch(_re.escape(q['frame_text']).replace(_re.escape('{X}'),'(.+?)'),q['prefix'],flags=_re.S)
            if m:names[q['fact']]=m.group(1)
    for q in qs:
        full=enc(q['prefix']);q['prefix_tokens']=full;X=names.get(q['fact'])
        i=q['prefix'].rfind(X) if (X and q['fmt']!='OCC') else -1
        q['dist_name']=None if i<0 else full-enc(q['prefix'][:i+len(X)])
MEAS=['bind','bind_abs','fam','answer','set','within','top1','rank']
R={}
for s in SEEDS:
    for st in (['base','aux'] if SETS=='all' else [SETS]):
        J=None
        for d_ in D.split(','):      # several output directories (P0 / P1 / P2 jobs): arms merged per seed and set, the queries must be identical
            p=f'{d_}/xfmt_s{s}.json'
            if not os.path.exists(p):continue
            K=json.load(open(p));add_dist(K['queries'])
            if J is None:J=K;continue
            assert [q['prefix'] for q in K['queries']]==[q['prefix'] for q in J['queries']],('different queries',p)
            for arm,v in K['scores'].items():
                if arm not in J['scores']:J['scores'][arm]=v;J['sources'][arm]=K['sources'].get(arm)
        if J is not None:R.setdefault(s,[]).append(J)
if not R:pr('no output');sys.exit(0)
pr(f'Cross-model U12 BindBench evaluation-format cross on the retrained final fast weights (e71_xmodel_fmt.py), seeds {sorted(R)}; context out = BOS + 8192-token neutral tail (the stored R1 context, full attention); 16 read facts x 16 candidates (12 exposed + 4 never), the same candidates and gold in every format.')
rq=[(s,arm,J['sources'][arm]['r1own_vs_stored_out_maxabs']) for s,Js in R.items() for J in Js for arm in J.get('sources',{}) if isinstance(J['sources'][arm],dict) and 'r1own_vs_stored_out_maxabs' in J['sources'][arm]]
if rq:pr(f'reproduction (a): own-frame R1 format rows vs the stock R1 read of the same weights: max abs over {len(rq)} (seed, arm) = {max(r[2] for r in rq):.4f}; worst {max(rq,key=lambda r:r[2])}')
# per seed: matrices per (arm, ctx, format, slot)
V=collections.defaultdict(dict);Q={};ARMS=set();FMTS=[]
for s,Js in R.items():
    cf=cands12(s)
    for J in Js:
        qs=J['queries'];Q.setdefault(s,[]).extend([dict(q,_set=J['sets']) for q in qs])
        slots=collections.defaultdict(dict)
        for i,q in enumerate(qs):
            key=q['fmt']
            slots[(key,q['frame'] if key in ('R1','R1O','PO','PN','OCC') else sorted([j for j,x in enumerate(qs) if x['fact']==q['fact'] and x['fmt']==key]).index(i))][q['fact']]=i
            if key=='R1' and q['own']:slots[('R1own',0)][q['fact']]=i
        for arm,sc in J['scores'].items():
            ARMS.add(arm)
            for ctx,M in sc.items():
                M=np.asarray(M);W=np.asarray(J['scores']['W0'][ctx])
                by=collections.defaultdict(list)
                for (fm,sl),ix in slots.items():
                    if len(ix)!=16:continue
                    rows=[ix[f] for f in range(16)];by[fm].append((perfact(M[rows],W[rows],cf),perfact(W[rows],W[rows],cf)))
                for fm,lst in by.items():
                    if fm not in FMTS:FMTS.append(fm)
                    V[(arm,ctx,fm)][s]={k:float(np.mean([x[0][k] for x in lst])) for k in MEAS}
                    V[(arm,ctx,fm)][s].update({'W0_'+k:float(np.mean([x[1][k] for x in lst])) for k in MEAS})
ORDER=[f for f in ('R1own','R1','EX','PO','PN','R1O','OCC') if f in FMTS];ARMS=['W0']+[x for x in ('NAT','ISO1','P0s','P1s','POWN','B64','B768','B1024') if x in ARMS]+sorted(ARMS-{'W0','NAT','ISO1','P0s','P1s','POWN','B64','B768','B1024'})
NAME={'R1own':'R1 (own frame = stored R1 item)','R1':'R1 (3 question frames)','EX':'Exact (4 name-first training prefixes)','PO':'Paraphrase (4 new frames, occupation)','PN':'Paraphrase without occupation','R1O':'R1 + occupation','OCC':'occupation only, no name'}
# stored-R1 reproduction
rep=[(s,arm,J['sources'][arm]['r1orig_vs_stored_dS1_maxabs']) for s,Js in R.items() for J in Js for arm in J.get('sources',{}) if isinstance(J['sources'][arm],dict) and 'r1orig_vs_stored_dS1_maxabs' in J['sources'][arm]]
if rep:pr(f'stored R1 reproduction (unchanged Packed.r1, own-frame rows, dS1 at e128 vs the source json): max abs over {len(rep)} (seed, arm) = {max(r[2] for r in rep):.4f}; worst {max(rep,key=lambda r:r[2])}')
miss=sorted({(s,arm) for s,Js in R.items() for J in Js for arm,v in J.get('sources',{}).items() if v=='missing'})
if miss:pr('missing weights (skipped):',miss)
def seedvals(arm,ctx,fm,k):d=V.get((arm,ctx,fm),{});return {s:d[s][k] for s in d}
def paired(A,B):return [A[s]-B[s] for s in A if s in B]
pr('\n==== 1. Absolute values per arm, context and format (mean over seeds [95 % t-CI]); W0 rows = the format prior')
for ctx in ('out',):
    pr(f'\n-- context {ctx}')
    for fm in ORDER:
        pr(f'  {NAME[fm]}')
        for arm in ARMS:
            d=V.get((arm,ctx,fm),{})
            if not d:continue
            line=f'    {arm:6s} n {len(d)}: '+' | '.join(f'{k} {ci([d[s][k] for s in d])}' for k in (['bind_abs','answer','set','within','top1','rank'] if arm=='W0' else ['bind','bind_abs','fam','answer','set','within','top1','rank']))
            pr(line)
pr('\n==== 2. Change vs W0 of the SAME format and context (arm - W0; binding / familiarity are already W0-corrected above)')
for ctx in ('out',):
    for fm in ORDER:
        for arm in ARMS[1:]:
            d=V.get((arm,ctx,fm),{})
            if not d:continue
            pr(f'  {ctx} {fm:5s} {arm:6s}: '+' | '.join(f'd{k} {ci([d[s][k]-d[s]["W0_"+k] for s in d])}' for k in ('answer','set','within','top1','rank')))
pr('\n==== 3. Format differences within an arm (seed-paired; W0-corrected matched binding, and top-1 / within-set NLL change vs W0)')
PAIRS=[('EX','R1own'),('PO','R1own'),('EX','PO'),('R1','R1own'),('PN','PO'),('R1O','R1'),('PN','R1')]
for ctx in ('out',):
    for arm in ARMS[1:]:
        for x,y in PAIRS:
            if (arm,ctx,x) not in V or (arm,ctx,y) not in V:continue
            b=paired(seedvals(arm,ctx,x,'bind'),seedvals(arm,ctx,y,'bind'));t=paired({s:V[(arm,ctx,x)][s]['top1']-V[(arm,ctx,x)][s]['W0_top1'] for s in V[(arm,ctx,x)]},{s:V[(arm,ctx,y)][s]['top1']-V[(arm,ctx,y)][s]['W0_top1'] for s in V[(arm,ctx,y)]})
            pr(f'  {ctx} {arm:6s} {x}-{y}: binding {ci(b)} | d top-1 vs W0 {ci(t)}')
pr('\n==== 4. Arm - NAT (and P1s - P0s, B64 - B1024) per format (seed-paired, W0-corrected binding) and interaction (arm - NAT)[format] - (arm - NAT)[R1 own]')
for ctx in ('out',):
    for arm,ref in [(x,'NAT') for x in ARMS if x not in ('W0','NAT')]+[('P1s','P0s'),('B64','B1024')]:
        for fm in ORDER:
            if (arm,ctx,fm) not in V or (ref,ctx,fm) not in V:continue
            dd=paired(seedvals(arm,ctx,fm,'bind'),seedvals(ref,ctx,fm,'bind'))
            line=f'  {ctx} {arm}-{ref} {fm:5s}: binding {ci(dd)} | familiarity {ci(paired(seedvals(arm,ctx,fm,"fam"),seedvals(ref,ctx,fm,"fam")))} | top-1 {ci(paired(seedvals(arm,ctx,fm,"top1"),seedvals(ref,ctx,fm,"top1")))}'
            if fm!='R1own' and (arm,ctx,'R1own') in V and (ref,ctx,'R1own') in V:
                base=dict(zip([s for s in V[(arm,ctx,'R1own')] if s in V[(ref,ctx,'R1own')]],paired(seedvals(arm,ctx,'R1own','bind'),seedvals(ref,ctx,'R1own','bind'))))
                cur=dict(zip([s for s in V[(arm,ctx,fm)] if s in V[(ref,ctx,fm)]],dd));line+=f' | interaction vs R1 own {ci([cur[s]-base[s] for s in cur if s in base])}'
            pr(line)
pr('\n==== 5. Context H - N per format (seed-paired, W0-corrected binding; W0 absolute binding)')
for arm in ARMS:
    for fm in ORDER:
        if (arm,'H',fm) not in V or (arm,'N',fm) not in V:continue
        k='bind_abs' if arm=='W0' else 'bind';pr(f'  {arm:6s} {fm:5s}: {k} H-N {ci(paired(seedvals(arm,"H",fm,k),seedvals(arm,"N",fm,k)))}')
pr('\n==== 6. Per query splits (gold advantage = d[gold] - mean d[11 exposed others], d = arm - W0 of the same query; units = seeds)')
def qsplit(arm,ctx,fmt,pred):
    out=[];t1=[]
    for s,Js in R.items():
        v=[];t=[]
        for J in Js:
            if arm not in J['scores']:continue
            M=np.asarray(J['scores'][arm][ctx]);W=np.asarray(J['scores']['W0'][ctx])
            for i,q in enumerate(J['queries']):
                if q['fmt']==fmt and pred(q):d=M[i]-W[i];v.append(d[0]-d[1:12].mean());t.append(float(M[i][:12].argmax()==0)-float(W[i][:12].argmax()==0))
        if v:out.append(float(np.mean(v)));t1.append(float(np.mean(t)))
    return out,t1
for ctx in ('out',):
    for arm in ARMS[1:]:
        for lab,fmt,pred in (('EX occupation before answer','EX',lambda q:q['occ_before']),('EX no occupation before answer','EX',lambda q:not q['occ_before']),('EX name->answer 1-2 tokens','EX',lambda q:q['dist_name'] is not None and q['dist_name']<=2),('EX 3-5 tokens','EX',lambda q:q['dist_name'] is not None and 3<=q['dist_name']<=5),('EX 6+ tokens','EX',lambda q:q['dist_name'] is not None and q['dist_name']>=6),
                             ('PO occupation unique among the 16','PO',lambda q:q['n_same_occ_world16']==0),('PO occupation shared','PO',lambda q:q['n_same_occ_world16']>0),('OCC occupation unique among the 32 stream facts','OCC',lambda q:q.get('n_same_occ_world32',q['n_same_occ_world16'])==0),('OCC occupation shared (32)','OCC',lambda q:q.get('n_same_occ_world32',q['n_same_occ_world16'])>0),('PN','PN',lambda q:True),('R1O','R1O',lambda q:True)):
            v,t=qsplit(arm,ctx,fmt,pred)
            if v:pr(f'  {ctx} {arm:6s} {lab:36s}: gold advantage {ci(v)} | d top-1 vs W0 {ci(t)}')
pr('\n==== 7. Name-occupation conflict (CF: PO frame with the name of f and the occupation of g, g unique in the world): name preference = d[place of f] - d[place of g] (d = arm - W0 of the same query; > 0 = the answer follows the name, < 0 = the occupation); also the W0 absolute preference and the share of queries where the arm puts f above g')
for ctx in ('out',):
    for arm in ARMS:
        v=[];sh=[];w0=[]
        for s,Js in R.items():
            a_=[];b_=[];c_=[]
            for J in Js:
                if arm not in J['scores']:continue
                M=np.asarray(J['scores'][arm][ctx]);W=np.asarray(J['scores']['W0'][ctx])
                for i,q in enumerate(J['queries']):
                    if q['fmt']!='CF':continue
                    j=q['conflict_idx'];d=M[i]-W[i];a_.append(d[0]-d[j]);b_.append(float(M[i][0]>M[i][j]));c_.append(W[i][0]-W[i][j])
            if a_:v.append(np.mean(a_));sh.append(np.mean(b_));w0.append(np.mean(c_))
        if v:pr(f'  {ctx} {arm:6s}: '+(f'W0 absolute name preference {ci(w0)} | share f > g {ci(sh)}' if arm=='W0' else f'name preference vs W0 {ci(v)} | share f > g {ci(sh)}'))
qq=[q for s in Q for q in Q[s]]
if qq:
    pr('\nquery features (all seeds): '+'; '.join(f'{fm}: n {sum(1 for q in qq if q["fmt"]==fm)}, name->answer tokens mean {np.mean([q["dist_name"] for q in qq if q["fmt"]==fm and q["dist_name"] is not None]) if any(q["fmt"]==fm and q["dist_name"] is not None for q in qq) else float("nan"):.1f}, occupation before answer {np.mean([q["occ_before"] for q in qq if q["fmt"]==fm]):.2f}, prefix tokens {np.mean([q["prefix_tokens"] for q in qq if q["fmt"]==fm]):.1f}' for fm in ('R1','EX','PO','PN','R1O','OCC','CF') if any(q['fmt']==fm for q in qq)))
    pr('facts whose occupation is shared with another read fact: '+', '.join(f'seed {s}: {sum(1 for q in Q[s] if q["fmt"] in ("R1",) and q["own"] and q["n_same_occ_world16"]>0)}/16' for s in sorted(Q)))
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
