"""Read context vs write context, U12 (1373 worlds 231..234) vs FQA (1380 worlds 211..218) (CPU only; NEW file; queue thread 12/07; Hans 12/07; descriptive; text statistics only, no model).
What the R1 read sees: BOS + 8192 tokens of neutral SQuAD dev paragraphs (e55_run.out_tail_8192, no name / place of the world) + the question prefix, then each candidate answer is scored; the SAME code in U12 and FQA.
What differs, measured here per world (mean over worlds [min, max]):
  1 composition of the write window: share of fact-sentence tokens vs background tokens per chunk (V2F fact rows see the other fact sentences + background in their clean state, V3F background only; the read context has 0 fact-sentence tokens)
  2 background text vs the read-context text: unigram JS divergence (bits, add-0.5 smoothing over the Llama-3 vocabulary) of the background tokens of the 128 chunks against the 8192-token SQuAD tail; fact-sentence tokens vs the tail for reference; share of background tokens that occur in the tail
  3 query frame vs write sentences, per read fact (16 facts): (a) content-word recall: share of the content words (lower case alphabetic words >= 4 letters not in a small stop list) of the read prefix that occur in the fact's own write sentences; the same against the sentences of the OTHER 15 read facts (confusability); (b) order: share of the fact's write sentences in which the gold answer string comes AFTER the first read-prefix content word that the sentence contains (the read puts the answer after the question); (c) gold answer occurrences / sentences
  python fq_readctx_analyze.py"""
import sys,json,os,random,re,collections
import numpy as np
ROOT='/home/solhnsol/workspace/TTT-MEMO/'
for p in ('scripts/exp07_write_ladder','scripts/exp07_write_ladder/e57','scripts/exp04_what_ttt_retains','scripts/exp05_write_dynamics'):sys.path.insert(0,ROOT+p)
from tokenizers import Tokenizer
TK=Tokenizer.from_file(ROOT+'data/tokenizer/llama3/tokenizer.json')
V=TK.get_vocab_size()
def squad_tail():
    d=json.load(open(ROOT+'data/squad/dev-v1.1.json'));paras=[p['context'] for x in d['data'] for p in x['paragraphs']]
    paras=[' '.join(x.split()) for x in paras[:400]];text='\n\n'.join(paras);ids=TK.encode(text).ids;return ids[:8191],text
TAIL,TAILTEXT=squad_tail()
def uni(ids):
    c=np.bincount(np.asarray(ids,np.int64),minlength=V+1000).astype(float)+0.5;return c/c.sum()
def js(p,q):
    m=(p+q)/2;kl=lambda a,b:float(np.sum(a*(np.log2(a)-np.log2(b))));return 0.5*kl(p,m)+0.5*kl(q,m)
PT=uni(TAIL)
STOP=set('that this with from have were been which their there about would could after before during where when what whose while these those into over under other than then also such some many most more only both each very just like said says made make used using being does done'.split())
cw=lambda s:{w for w in re.findall(r'[a-z]{4,}',s.lower()) if w not in STOP}
def stats_world(label,chunks,facts,prefix,gold,sent_text):
    """chunks: list of dict(ids, sents=[dict(fact,start,end)]); facts: ids 0..15; prefix[f]: read prefix string; gold[f]: gold answer; sent_text(chunk_idx, sent) -> text"""
    nf=[];bgids=[];fids=[]
    for c in chunks:
        m=np.zeros(len(c['ids']),bool)
        for x in c['sents']:m[int(x['start']):int(x['end'])]=True
        nf.append(m.sum());ids=np.asarray(c['ids']);bgids.append(ids[~m]);fids.append(ids[m])
    bg=np.concatenate(bgids);fa=np.concatenate(fids)
    out=dict(fact_share=float(np.mean(nf))/1024,js_bg=js(uni(bg),PT),js_fact=js(uni(fa),PT),bg_cov=float(np.mean(np.isin(bg,np.asarray(TAIL)))),fact_cov=float(np.mean(np.isin(fa,np.asarray(TAIL)))))
    S=collections.defaultdict(list)
    for k,c in enumerate(chunks):
        for x in c['sents']:S[int(x['fact'])].append(sent_text(k,x))
    rec=[];recO=[];order=[];occ=[]
    for f in range(16):
        P=cw(prefix[f]);own=set().union(*[cw(t) for t in S[f]]) if S[f] else set();oth=set().union(*[cw(t) for g in range(16) if g!=f for t in S[g]])
        rec.append(len(P&own)/max(1,len(P)));recO.append(len(P&oth)/max(1,len(P)))
        o=[];oc=[]
        for t in S[f]:
            i=t.find(gold[f]);oc.append(t.count(gold[f]))
            pos=[t.lower().find(w) for w in P if w in t.lower()]
            if i>=0 and pos:o.append(float(i>min(pos)))
        order.append(np.mean(o) if o else np.nan);occ.append(np.mean(oc) if oc else np.nan)
    out.update(recall_own=float(np.mean(rec)),recall_other=float(np.mean(recO)),answer_after=float(np.nanmean(order)),gold_per_sent=float(np.nanmean(occ)),sents_per_fact_chunk=float(np.mean([len(S[f]) for f in range(16)]))/len(chunks))
    return out
RES={'U12':[],'FQA':[]}
# ---- U12 worlds
import e59_u12 as U
U.install();import gen_facts as G
import e55_run as R55,e57_syn_pass as SP,e57_oracle_run as OR
enc=G.load_enc(ROOT+'data/tokenizer/llama3/tokenizer.json');QF=__import__('gen_world_ctl').QFRAMES;_ro=list(OR.register_cell(U.CELL)['read_apps'])
for seed in (231,232,233,234):
    enc,w,_tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps=set(_ro),arms=['NAT']);ch=G.realize(w)      # 12/09 fix: the real build call (bg='pool' = the book pool of the runs); 12/07 version used G.default_bg() (synthetic filler) for the background statistics
    fx={f['id']:f for f in w['facts']};ids=lambda f:int(f)
    prefix={f:QF[int(f)%len(QF)].format(X=fx[str(f)]['X'] if str(f) in fx else fx[f]['X']) for f in range(16)}
    gold={f:(fx[str(f)] if str(f) in fx else fx[f])['P'] for f in range(16)}
    chunks=[dict(ids=c['ids'],sents=[x for x in c['sents'] if int(x['fact'])<32]) for c in ch]
    RES['U12'].append(stats_world(seed,chunks,None,prefix,gold,lambda k,x:x['text']))
# ---- FQA worlds
WD=ROOT+'experiments/exp07_write_ladder/fq/worlds_web/e2e/'
for s in range(211,219):
    w=json.load(open(WD+f'fq_{s-10}_cap3_VAR_w0.json'))
    prefix={f:w['facts'][f]['question'].replace('Question:','').replace('Answer:','').strip() for f in range(16)}
    gold={f:w['facts'][f]['gold'] for f in range(16)}
    chunks=[dict(ids=w['chunk_ids'][k],sents=w['chunk_sents'][k]) for k in range(len(w['chunk_ids']))]
    def st(k,x,w=w):return w['facts'][int(x['fact'])]['anchors'][int(x['anchor'])]['text']
    RES['FQA'].append(stats_world(s,chunks,None,prefix,gold,st))
print('Read context (R1) = BOS + 8192-token SQuAD tail in both: 0 fact-sentence tokens; SQuAD tail unigram stats vs worlds below. mean over worlds [min,max]; U12 n=4, FQA n=8')
names=[('fact_share','fact-sentence token share of a chunk'),('js_bg','JS(bg tokens, SQuAD tail) bits'),('bg_cov','share of bg tokens that occur in the tail'),('js_fact','JS(fact-sentence tokens, SQuAD tail) bits'),('fact_cov','share of fact-sentence tokens that occur in the tail'),('recall_own','read-prefix content words found in the fact own write sentences'),('recall_other','read-prefix content words found in the OTHER 15 facts sentences'),('answer_after','share of own sentences with the gold AFTER the first prefix word'),('gold_per_sent','gold string occurrences per own sentence'),('sents_per_fact_chunk','own sentences per fact and chunk')]
for k,nm in names:
    row=[]
    for g in ('U12','FQA'):
        v=np.array([r[k] for r in RES[g]]);row.append(f'{g} {v.mean():.3f} [{v.min():.3f},{v.max():.3f}]')
    print(f'  {nm:62s} '+' | '.join(row))
print('window composition seen by a fact row (8192 earlier tokens + current chunk): V2F other-fact share = fact share, V3F = 0 (background only); R1 read = 0')
