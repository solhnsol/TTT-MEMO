"""P0 #6 sentence-frame / style surface statistics, step 2 (E59 [S1216-STYLE] items 1 and 4, [S1216-STYLE-OK]; CPU only; NEW file; implementation thread 12/16; descriptive, no threshold). Reads the sentence files of e59_style_extract.py and compares every read context with the written streams using the same statistics.
Per set (per seed / world): sentences; Llama-3 tokens per sentence (mean, median, p10-p90; full sentence and 'frame' = the sentence without its entity slot tokens); words per sentence; total tokens; mean word length; type/token ratio of the frame words (computed on 250-sentence samples so sets of different size are comparable); share of function words; POS composition (NLTK averaged perceptron tagger on the full sentence, coarse groups).
Distances (POS also with NNP / NNPS merged into NN / NNS = 'posm', so that real names vs animal / plant nouns in the slots do not count; Jensen-Shannon DISTANCE = sqrt of the JS divergence, base 2, 0 = same distribution, 1 = disjoint): frame-word unigram (lowercased alphabetic words; entity slots removed, so the names / places / nouns of the views do not count), POS-tag unigram, sentence length (frame tokens, bins of 2). Each context is compared with the written view of its writer; small sets give larger JS by sampling alone, so every distance is printed with a SIZE-MATCHED FLOOR = mean JS between random subsets of the written view with the context's sentence count and the whole written view (20 draws).
  python e59_style_stats.py --dir experiments/exp07_write_ladder/style [--nltk-data DIR] [--out FILE]      (needs nltk + the averaged_perceptron_tagger_eng data; no model)"""
import sys,os,json,re,random,math,glob,collections
import numpy as np
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
D=g('--dir','experiments/exp07_write_ladder/style');OUT=g('--out')
import nltk
if g('--nltk-data'):nltk.data.path.insert(0,g('--nltk-data'))
L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WORD=re.compile(r"[a-z]+(?:'[a-z]+)?")
FUNC=set("a an the of in on at by to for from with as and or but if then that which who whom whose what when where while than so not no nor be is was were are been being has have had do does did it its he she they them his her their this these those there here one some any all each every".split())
COARSE=[('NOUN',('NN','NNS')),('PROPN',('NNP','NNPS')),('VERB',('VB','VBD','VBG','VBN','VBP','VBZ','MD')),('ADJ',('JJ','JJR','JJS')),('ADV',('RB','RBR','RBS','WRB')),('ADP',('IN','TO','RP')),('DET',('DT','PDT','WDT')),('PRON',('PRP','PRP$','WP','WP$','EX')),('NUM',('CD',)),('CONJ',('CC',)),('PUNCT',(',','.',':','``',"''",'(',')','#','$'))]
def coarse(t):
    for nm,tags in COARSE:
        if t in tags:return nm
    return 'OTHER'
TAGC={}
def tags(text):
    if text not in TAGC:TAGC[text]=[t for _,t in nltk.pos_tag(nltk.word_tokenize(text) if False else re.findall(r"\w+(?:'\w+)?|[^\w\s]",text))]
    return TAGC[text]
def dist(counter):
    tot=sum(counter.values());return {k:v/tot for k,v in counter.items()} if tot else {}
def jsd(p,q):
    keys=set(p)|set(q);m={k:0.5*(p.get(k,0)+q.get(k,0)) for k in keys}
    kl=lambda x:sum(v*math.log2(v/m[k]) for k,v in x.items() if v>0);return math.sqrt(max(0.0,0.5*kl(p)+0.5*kl(q)))
def words(sents,key='frame'):return collections.Counter(w for x in sents for w in WORD.findall(x[key].lower()))
def postag(sents):return collections.Counter(t for x in sents for t in tags(x['text']))
def posm(sents):return collections.Counter({'NNP':'NN','NNPS':'NNS'}.get(t,t) for x in sents for t in tags(x['text']))      # proper nouns merged into nouns: the entity slots (names / places vs animal / plant nouns) do not count
def lenhist(sents):return collections.Counter(x['ntok_frame']//2 for x in sents)
def stats(sents):
    nt=np.array([x['ntok'] for x in sents]);nf=np.array([x['ntok_frame'] for x in sents]);nw=np.array([len(x['text'].split()) for x in sents]);W=[w for x in sents for w in WORD.findall(x['frame'].lower())]
    rng=random.Random(0);ttr=[]
    for _ in range(10):
        sub=rng.sample(sents,min(250,len(sents)));ws=[w for x in sub for w in WORD.findall(x['frame'].lower())];ttr.append(len(set(ws))/max(1,len(ws)))
    pc=collections.Counter(coarse(t) for x in sents for t in tags(x['text']));tot=sum(pc.values())
    return dict(n=len(sents),tok=float(nt.mean()),tok_med=float(np.median(nt)),tok_p10=float(np.percentile(nt,10)),tok_p90=float(np.percentile(nt,90)),ftok=float(nf.mean()),words=float(nw.mean()),total_tok=int(nt.sum()),wlen=float(np.mean([len(w) for w in W])) if W else float('nan'),ttr250=float(np.mean(ttr)),func=float(np.mean([w in FUNC for w in W])) if W else float('nan'),pos={k:pc.get(k,0)/tot for k,_ in COARSE+[('OTHER',())]})
def floor(ref,n,fn,draws=20):
    rng=random.Random(1);R=dist(fn(ref));return float(np.mean([jsd(dist(fn(rng.sample(ref,min(n,len(ref))))),R) for _ in range(draws)]))
def run(kind,files,pairs,order):
    per={};
    for f in files:
        S=json.load(open(f));lab=re.findall(r'_[sw](\d+)\.json',f)[0];res={'stats':{k:stats(v) for k,v in S.items()},'js':{}}
        for ctx,ref in pairs:
            if ctx not in S or ref not in S:continue
            for nm,fn in (('word',words),('pos',postag),('posm',posm),('len',lenhist)):
                res['js'][(ctx,ref,nm)]=(jsd(dist(fn(S[ctx])),dist(fn(S[ref]))),floor(S[ref],len(S[ctx]),fn))
        per[lab]=res;pr(f'  {kind} {lab}: done ({len(S)} sets)')
    labs=sorted(per);agg=lambda vals:f'{np.mean(vals):7.3f} [{min(vals):.3f}-{max(vals):.3f}]'
    pr(f'\n== {kind.upper()}: per set, mean over {len(labs)} {"seeds" if kind=="u12" else "worlds"} [min-max]')
    pr('  set     | sentences | tokens / sentence (median, p10-p90) | frame tokens | words | total tokens | word length | TTR (250 sent.) | function-word share')
    for k in order:
        V=[per[l]['stats'][k] for l in labs if k in per[l]['stats']]
        if not V:continue
        f=lambda key:agg([v[key] for v in V]);pr(f'  {k:7s} | {f("n")} | {f("tok")} ({np.mean([v["tok_med"] for v in V]):.1f}, {np.mean([v["tok_p10"] for v in V]):.1f}-{np.mean([v["tok_p90"] for v in V]):.1f}) | {f("ftok")} | {f("words")} | {f("total_tok")} | {f("wlen")} | {f("ttr250")} | {f("func")}')
    pr('  POS composition (share of tagged tokens, mean over '+('seeds' if kind=='u12' else 'worlds')+'): '+' '.join(k for k,_ in COARSE)+' OTHER')
    for k in order:
        V=[per[l]['stats'][k]['pos'] for l in labs if k in per[l]['stats']]
        if V:pr(f'  {k:7s} '+' '.join(f'{np.mean([v[p] for v in V]):.3f}' for p,_ in COARSE+[('OTHER',())]))
    pr(f'  JS distance to the written view (word unigram of the frame words | POS unigram | POS with proper nouns merged into nouns | frame length); each: value [min-max] / size-matched floor')
    for ctx,ref in pairs:
        row=[]
        for nm in ('word','pos','posm','len'):
            v=[per[l]['js'][(ctx,ref,nm)] for l in labs if (ctx,ref,nm) in per[l]['js']]
            if v:row.append(f'{nm} {np.mean([x[0] for x in v]):.3f} [{min(x[0] for x in v):.3f}-{max(x[0] for x in v):.3f}] / {np.mean([x[1] for x in v]):.3f}')
        if row:pr(f'  {ctx:5s} vs {ref:7s}: '+' | '.join(row))
    return per
pr('Style surface statistics (P0 #6 items 1 and 4); sentence files from e59_style_extract.py in '+D)
U12_ORDER=['W_real','W_X2','W_XL','R8c','N','G1N','G2N','G2O','L','XF','G1L','G2La','G2Lb','B','R1']
U12_PAIRS=[(c,'W_X2') for c in ('N','G1N','G2N','G2O','R8c','L','G1L','G2La','G2Lb','XF','B','R1')]+[(c,'W_XL') for c in ('L','G1L','G2La','G2Lb','XF','N','G2N','B','R1')]+[(c,'W_real') for c in ('R8c','G2O','B','R1')]
run('u12',sorted(glob.glob(f'{D}/u12_sents_s*.json')),U12_PAIRS,U12_ORDER)
FQ_ORDER=['W_real','R8c','B','WEB','R1']
run('fq',sorted(glob.glob(f'{D}/fq_sents_w*.json')),[(c,'W_real') for c in ('R8c','B','WEB','R1')]+[('WEB','B'),('R1','B')],FQ_ORDER)
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
