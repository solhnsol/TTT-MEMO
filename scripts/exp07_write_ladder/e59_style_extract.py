"""P0 #6 sentence-frame / style surface statistics, step 1: sentence extraction (E59 [S1216-STYLE] items 1 and 4, [S1216-STYLE-OK] Hans 12/16 17:48 KST "CPU 점검 먼저"; CPU only, no model; NEW file; implementation thread 12/16). Token counts per sentence (Llama-3 tokenizer, the sentence text re-tokenised alone: ntok, ntok_frame) are stored. Writes, per U12 seed / FQ world, the sentences of every written stream and read context as text (full text and 'frame' text = the same sentence with the entity slot tokens removed: U12 name + place, FQ answer); e59_style_stats.py computes the statistics.
U12 (seeds 231..238; e59_genctx worlds and contexts, chunks 120..127 for contexts):
  written streams (all 128 chunks, the fact rows' view): W_real (V2F; V3F writes the same tokens), W_X2 (X2F), W_XL (XLF);
  contexts: R8c (real fact sentences), N = X2, L = XL, XF (ledger, new combination per sentence), G1N, G1L, G2N, G2La, G2Lb, G2O, B (background = the non-fact tokens of chunks 120..127), R1 (the SQuAD tail of e55_run.out_tail_8192, same paragraphs and filter, no BOS).
FQ (worlds 211..218; fq_e2e install): W_real (anchor sentences of the written stream, 128 chunks), R8c (fact sentences of chunks 120..127), B (non-fact tokens of chunks 120..127), WEB (web8 tail never written), R1 (SQuAD tail).
Background / R1 / WEB text is split into sentences at . ! ? followed by space (a piece is kept when it starts with a capital / digit and ends with . ! ?, >= 3 words; background runs of a chunk are joined with a space first).
  python3 e59_style_extract.py --u12 231,...,238 --fq 211,...,218 --out DIR"""
import sys,os,json,re,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;CC=list(range(120,128))
SPLIT=re.compile(r'(?<=[.!?])\s+')
def squad_text(forbid):
    d=json.load(open(ROOT/'data/squad/dev-v1.1.json'));paras=[p['context'] for x in d['data'] for p in x['paragraphs']]
    paras=[' '.join(x.split()) for x in paras[:400]];paras=[x for x in paras if not any(nm in x for nm in forbid)];return paras
OKS=re.compile(r'^["\'(\u201c]?[A-Z0-9].*[.!?]["\')\u201d]?$')
def split_span(text):
    """sentences of a text span: pieces between . ! ? + space that start with a capital / digit (optionally after a quote) and end with . ! ? (optionally before a quote), >= 3 words; a cut-off piece at either end fails the test"""
    return [x.strip() for x in SPLIT.split(text) if OKS.match(x.strip()) and len(x.split())>=3]
def fact_sents(tk,ids,ap_rows,chunks):
    out=[]
    for c,rows in zip(chunks,ap_rows):
        for d in rows:
            a,b=d['span'];slot=set(d.get('name',[]))|set(d.get('place',[]));base=c*CH
            out.append(dict(text=tk.decode([int(x) for x in ids[base+a:base+b]]).strip(),frame=tk.decode([int(ids[base+i]) for i in range(a,b) if i not in slot]).strip()))
    return out
def bg_sents(tk,ids,ap_rows,chunks):
    out=[]
    for c,rows in zip(chunks,ap_rows):
        m=np.ones(CH,bool)
        for d in rows:m[d['span'][0]:d['span'][1]]=False
        seg=[];toks=ids[c*CH:(c+1)*CH]
        runs=[];cur=[]
        for i in range(CH):
            if m[i]:cur.append(int(toks[i]))
            elif cur:runs.append(cur);cur=[]
        if cur:runs.append(cur)
        out+=[dict(text=s,frame=s) for s in split_span(' '.join(tk.decode(r).strip() for r in runs))]
    return out
def text_sents(tk,ids_or_text):
    t=ids_or_text if isinstance(ids_or_text,str) else tk.decode([int(x) for x in ids_or_text]);return [dict(text=s,frame=s) for s in split_span(t)]
def u12(seed):
    import e59_genctx as GC,e55_run as R55,e59_forminfo as FI
    W,C=GC.contexts(seed);tk=W.tk;S={}
    for kd,nm in (('X1','W_real'),('X2','W_X2'),('XL','W_XL')):st=FI.build(W.w,W.ids0,tk,kd,W.enc)[0];S[nm]=fact_sents(tk,st,W.ap0,range(128))
    G0=GC.g0_contexts(W);sl=lambda c:[W.ap0[x] for x in CC]
    for kd,nm in (('R8c(real)','R8c'),('X2','N'),('XL','L'),('XF','XF')):
        ids=np.concatenate([np.zeros(CC[0]*CH,np.int64),G0[kd]['ids']]);S[nm]=fact_sents(tk,ids,[W.ap0[x] for x in CC],CC)
    for nm in ('G1N','G1L','G2N','G2La','G2Lb','G2O'):
        c=C[nm];ids=np.concatenate([np.zeros(CC[0]*CH,np.int64),c['ids']]);S[nm]=fact_sents(tk,ids,c['ap'],CC)
    S['B']=bg_sents(tk,W.ids0,[W.ap0[x] for x in CC],CC)
    S['R1']=[dict(text=s,frame=s) for p in squad_text(R55.forbid_list(W.w)) for s in SPLIT.split(p) if s.strip()]
    r1tok=0;keep=[]
    for x in S['R1']:
        n=len(tk.encode(x['text'],add_special_tokens=False).ids)
        if r1tok+n>8191:break
        keep.append(x);r1tok+=n
    S['R1']=keep;return S
def fq(world):
    import fq_e2e as FQ
    FQ.install();import e55_run as R55,e59_leak_probe as LP
    enc,w,tf=R55.build(type('A',(),dict(seed=world))(),world,read_apps={8,16,32,64,96,128});ids=np.asarray(R55.streams(w,enc)['A'][0],np.int64);tk=LP.tk_load();ap,_,_=FQ.fq_answer_positions(w,None,128);S={}
    S['W_real']=fact_sents(tk,ids,ap,range(128));S['R8c']=fact_sents(tk,ids,[ap[c] for c in CC],CC);S['B']=bg_sents(tk,ids,[ap[c] for c in CC],CC)
    W8=json.load(open(FQ.WDIR.parent/'web8_e2e.json'))['ids'];S['WEB']=text_sents(tk,W8)
    keep=[];n0=0
    for p in squad_text(R55.forbid_list(w)):
        for s in SPLIT.split(p):
            if not s.strip():continue
            n=len(tk.encode(s,add_special_tokens=False).ids)
            if n0+n>8191:break
            keep.append(dict(text=s,frame=s));n0+=n
        if n0+1>8191:break
    S['R1']=keep;return S
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;out=pathlib.Path(g('--out',str(ROOT/'experiments/exp07_write_ladder/style')));out.mkdir(parents=True,exist_ok=True)
    import e59_leak_probe as LP
    TK=LP.tk_load();ntok=lambda t:len(TK.encode(t,add_special_tokens=False).ids)
    def addn(S):
        for v in S.values():
            for x in v:x['ntok']=ntok(x['text']);x['ntok_frame']=ntok(x['frame'])
        return S
    for s in [int(x) for x in g('--u12','').split(',') if x]:
        S=addn(u12(s));json.dump(S,open(out/f'u12_sents_s{s}.json','w'));print('u12',s,{k:len(v) for k,v in S.items()},flush=True)
    for s in [int(x) for x in g('--fq','').split(',') if x]:
        S=addn(fq(s));json.dump(S,open(out/f'fq_sents_w{s}.json','w'));print('fq',s,{k:len(v) for k,v in S.items()},flush=True)
