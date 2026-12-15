"""Generalisation read contexts of Write x Read stage 3 (E59 [S1214-WXR-OK] 'generalisation read' + [S1215-WXR-G2L]; Hans 12/15 11:31 KST approved, with three conditions; CPU, no model; NEW file, no existing file is changed (job 1387 runs e59_cleanread / e59_nametest / e59_forminfo); implementation thread 12/15).
The read weights were written on the U12 stream of seed s (chunks 0..127). Every context here is 8 chunks (8192 tokens) of text the weights NEVER wrote, chunks 120..127 of:
  G1  = the SECOND fact world of gen_facts.build_fact_world (decoy 'world': dseed = s + 100000, names / places disjoint from the experiment world, the same 300-frame bank, background = the second half of the pool, which the experiment stream does not use). Building it does not change the experiment stream (sha asserted).
        G1B background only (every fact sentence hidden, = R8b) | G1O the real second-world sentences (own index hidden, = R8c) | G1N X2 rule on the second world: its frames, the experiment world's FIRST noun set (noun of name / place of fact index f) | G1L XL rule: the fixed ledger frame of the writing frame number (the SAME bank as XLF wrote) with the first noun set.
  G2  = new sentences in NEW frames: G2N / G2O = the second world re-streamed (same background units, same chunk seeds) with 300 NEW narrative frames composed from the frame_bank.py parts (gen 'sentence' mode, none equal to a writing frame), nouns (G2N) or the second world's real names / places (G2O); G2La = the second-world layout with a SECOND fixed ledger bank from the FIRST phrase list (only the random key differs: seen pieces, new arrangement); G2Lb = the same rule with the SECOND phrase list NF2_* (new words, the same token lengths per piece: [S1215-WXR-G2L]).
Hidden from the question rows: the second-world sentences of the question's own fact INDEX (so 31 fact-like sentences stay visible, as in R8c) or every fact sentence (G1B); --hide-first as in job 1377. No context contains a candidate place of the questions (the O contexts have no exposed wrong candidate in the window: no candidate competition).
Hans condition 3 (12/15): no name or place of the experiment world (32 facts, control names, the 4 never-exposed candidates) occurs in a context as a token sequence (with or without a leading space): asserted per context; first-token overlaps of the 16 candidate places are counted and reported.
Template repetition, the three criteria (Hans condition 1, stated with every number): (ga) frame number: a context sentence's writing-frame number occurs in the written stream (by construction 1 for G0 / G1, 0 for G2 narrative; ledger: the fixed ledger frame); (na) literal: the sentence's token sequence with the two noun slots removed equals that of a sentence of the written stream; (da) 3-gram: share of the sentence's token 3-grams (none touching a noun slot) that occur in the fact sentences of the written stream. Written stream = the fact rows' view of the write condition: V2F = the real stream (V3F wrote the same tokens with every other sentence hidden; its view of other sentences is none), X2F = the X2 stream, XLF = the XL stream; (a) chunks 0..127 (the read chunks 120..127 included), (b) chunks 0..119 only.
  contexts(seed) -> dict name -> dict(ids [8192] np.int64, chunks (128 chunk dicts with 'sents'; the read uses 120..127), hide 'R8b' | 'R8c', ap (answer positions of chunks 120..127 for the noun slots))
  python3 e59_genctx.py --selftest [--seeds 231,...] [--out FILE]      CPU, ~1 min per seed"""
import sys,pathlib,random,re,json,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;K=127;CC=list(range(120,128));NREAD=16
GNAMES=('G1B','G1O','G1N','G1L','G2N','G2O','G2La','G2Lb')
NF2_PRE_A=["In the steward's roll,","As best the guild register tells,","Across the harbour manifest,","Upon the ninth leaf,","Midway through the returns,","Curiously still,","As the muster runs,","Within the lists from that season,","With scant remark,","Higher up,","Underneath,","Later,","There","Thus"]
NF2_PRE_B=['',' one sees',' lies the',' the term',' an item naming',' notice of',' close by',' beneath the tab marked',' beyond',' the keeper set down',' a later keeper scratched in',' the top row holds',' the caption runs',' you meet',' follows',' stands',' the third row, in yellow, lists',' a blotted stamp along the spine itself names']
NF2_MID_C=[' with',';',' alongside',' atop',' beneath',' behind',', one gathers,',', strangely,',' yet lower',' if not',', a later keeper wrote,',', by another scribe,']
NF2_MID_D=['',' likewise',' deep beneath',' squarely behind',' grouped within',' set opposite',' copied across',' matched up to',' six rows beneath',' with the very nib as',' upon the leaf opposite',' too',' close upon',' five cramped rows beneath the item for']
NF2_POST_E=[' along the edge',' toward the foot of that leaf',' once the wax had set',' where the binding had split',' beneath a broken stamp',' across four empty rows',' with blue chalk',' several times',' upon a thin strip',' by the corner of the cover']
NF2_POST_F=['',', yet none objected',', while the sums were left undone',', that the inspector overlooked',', so the elder keeper claimed',', from causes quite lost',', where it has remained',', or thereabouts',', should the catalogue hold good']
NF2_POST_G=['.',' in brief.',' that quarter.',' ahead of the thaw.',' by torchlight.',' directly afterwards.',' in due course.',' even at present.',' till some weeks past the thaw.',' through the whole of that bleak month.']
NF2=(NF2_PRE_A,NF2_PRE_B,NF2_MID_C,NF2_MID_D,NF2_POST_E,NF2_POST_F,NF2_POST_G)
def pools(tk,lists):
    """token-id phrases by exact token length, the rule of e59_forminfo.newframe_pools for any 7 lists (the first two pre words without a B piece are skipped)"""
    t=lambda s:tk.encode(s,add_special_tokens=False).ids;PA,PB,MC,MD,PE,PF,PG=lists;P={'pre':{},'mid':{},'post':{}}
    for a in PA:
        for b in PB:
            if a in PA[-2:] and not b:continue
            v=t(a+b);P['pre'].setdefault(len(v),[]).append((a+b,v))
    for c in MC:
        for d in MD:v=t(c+d);P['mid'].setdefault(len(v),[]).append((c+d,v))
    for e in PE:
        for f in PF:
            for g in PG:v=t(e+f+g);P['post'].setdefault(len(v),[]).append((e+f+g,v))
    P['pre'][0]=[('',[])];return P
def new_frames(n=300):
    """n new narrative frames from the frame_bank.py parts (mode 'sentence'), none equal to a writing frame; word-length distribution of the 300 writing frames"""
    import gen_world_ctl as G0,frame_bank as FB
    fr300=G0.frame_bank('300',0,0,0)[0];bank,info=FB.make('sentence',1,200,fr300,'E59genctx|G2frames');new=[x for x in bank if x not in set(fr300)];assert len(new)>=n,len(new);return new[:n],fr300
class Worlds:
    """the experiment world (built exactly as e59_cleanread / e59_nametest build it: same items and never-exposed candidates) and its second world"""
    def __init__(self,seed):
        import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,gen_facts as G,e59_leak_probe as LP,e59_forminfo as FI
        U.install();self.seed=seed;a=SP.synth_args(seed,U.CELL);enc,w,tf=R55.build(a,seed,read_apps={16,32,64,128},arms=['NAT']);S=R55.streams(w,enc);self.ids0=np.asarray(S['A'][0],np.int64);self.sha=S['A'][1]
        self.UX=G.fresh_places(w,enc,4);self.enc=enc;self.w=w;self.tk=LP.tk_load();self.t=lambda s:self.tk.encode(s,add_special_tokens=False).ids
        bg=G.default_bg_pool(seed,enc,G.reference_grams(enc,ROOT),books=G.cell_books(a.cell));self.bg=bg
        w2=G.cell_world(seed,a.cell,enc,bg,decoys=('names','world'),read_apps=(16,32,64,128));assert G.stream_sha(G.realize(w2))==self.sha,'building the second world changed the experiment stream'
        D=w2['decoy'];self.wD={'seed':D['seed'],'facts':[dict(f) for f in D['facts']],'chunks':D['chunks'],'place_len':w['place_len']};self.idsD=np.asarray(G.stream_ids(D['chunks']),np.int64)
        self.T=FI.tables(w,self.ids0,self.tk,enc);self.ap0,m0,_=LP.answer_positions(w,self.tk,128)
        self.renamed=self._rename(G,LP)      # Hans condition 3: a second-world name / place that is also an experiment name / place / never-exposed candidate is renamed (token-exact, layout kept)
        self.apD,mD,_=LP.answer_positions(self.wD,self.tk,128);assert m0==0 and mD==0,(m0,mD)
        self.half=len(bg)//2;self.sep=w['sep']
    def _rename(self,G,LP):
        """The never-exposed candidates (fresh_places of the experiment world built WITHOUT the second world, as every read builds it) are not excluded from the second world's places, so a second-world place can be a candidate (seen for some seeds). Such a second-world name / place is replaced in every chunk by a fresh word of the same generator class whose tokenisation has the same length with and without a leading space and in every possessive / sentence-start form found; the replacement is checked to occur nowhere else. Returns [(fact, field, old, new, occurrences)]."""
        forb=set(forbidden(self));used=forb|{f['X'] for f in self.wD['facts']}|{f['P'] for f in self.wD['facts']};out=[];ids=self.idsD.copy();t=self.t
        for f in self.wD['facts']:
            for fld,pool in (('X',[a+b for a in G.SYL1X for b in G.SYL2X]),('P',[a+b for a in G.PL_PREX for b in G.PL_SUFX])):
                old=f[fld]
                if old not in forb:continue
                vs=[t(' '+old),t(old)];cand=[x for x in sorted(set(pool)-used) if [len(t(' '+x)),len(t(x))]==[len(v) for v in vs] and len(t(' '+x+"'s"))==len(t(' '+old+"'s")) and len(t(x+"'s"))==len(t(old+"'s"))]
                assert cand,('no replacement word',old);new=random.Random(f'E59genctx|rename|{self.seed}|{f["id"]}|{fld}').choice(cand);used.add(new);n=0
                for v_old,v_new in ((t(' '+old),t(' '+new)),(t(old),t(new))):
                    v_old=np.asarray(v_old);pos=[q for q in np.where(ids[:len(ids)-len(v_old)+1]==v_old[0])[0] if np.array_equal(ids[q:q+len(v_old)],v_old)]
                    for q in pos:ids[q:q+len(v_old)]=v_new;n+=1
                f[fld]=new;out.append((int(f['id']),fld,old,new,n))
        if out:
            self.idsD=ids;self.wD['chunks']=[dict(c,ids=[int(x) for x in ids[i*CH:(i+1)*CH]]) for i,c in enumerate(self.wD['chunks'])]
        return out
def alter(W,view,ids,ap,kind,key='E59forminfo|bank',P=None):
    """the X2 / XL rules of e59_forminfo.build on any world view (positions unchanged): nouns of fact INDEX f from the experiment world's first noun set; XL frame pieces = random.Random(f'{key}|{writing frame}|{part}|{length}').choice(P[part][length])"""
    import e59_forminfo as FI
    ids=np.array(ids,np.int64,copy=True);t=W.t;T=W.T;ch=view['chunks']
    for k in range(len(ch)):
        frame_of={int(x['fact']):int(x['frame']) for x in ch[k]['sents']}
        for d in ap[k]:
            f=int(d['fact']);a,b=d['span'];base=k*CH
            for pos,word in ((d['name'],T['noun_name'][f]),(d['place'],T['noun_place'][f])):
                v=FI._fit(t,word,len(pos),pos[0]!=a)
                for p_,v_ in zip(pos,v):ids[base+p_]=v_
            if kind=='XL':
                s1,s2=sorted([list(d['name']),list(d['place'])]);need=(s1[0]-a,s2[0]-s1[-1]-1,b-s2[-1]-1);parts=[]
                for nm_,L_ in zip(('pre','mid','post'),need):assert P[nm_].get(L_),('no phrase of this length',nm_,L_);parts.append(random.Random(f'{key}|{frame_of[f]}|{nm_}|{L_}').choice(P[nm_][L_]))
                for p_,v_ in zip(range(a,s1[0]),parts[0][1]):ids[base+p_]=v_
                for p_,v_ in zip(range(s1[-1]+1,s2[0]),parts[1][1]):ids[base+p_]=v_
                for p_,v_ in zip(range(s2[-1]+1,b),parts[2][1]):ids[base+p_]=v_
    return ids
def restream(W,bank,names):
    """the second world re-streamed with another frame bank: same facts / frame indices / chunk seeds / background units; names = 'real' (second-world names and places) | 'nouns' (first noun set of the experiment world)"""
    import gen_facts as G,e59_leak_probe as LP
    D=W.wD;F=[dict(f) for f in D['facts']]
    if names=='nouns':
        for f in F:f['X']=W.T['noun_name'][int(f['id'])];f['P']=W.T['noun_place'][int(f['id'])]
    u=G.make_units(W.bg[W.half:],W.enc,W.sep);ch,_,_=G._stream(F,32,1,1,128,bank,W.enc,u,D['seed'],'decoy',W.sep);view={'seed':D['seed'],'facts':F,'chunks':ch,'place_len':W.w['place_len']}
    ap,miss,_=LP.answer_positions(view,W.tk,128);assert miss==0,miss;return view,np.asarray(G.stream_ids(ch),np.int64),ap
def contexts(seed,W=None):
    import e59_forminfo as FI
    W=W or Worlds(seed);out={};P1=FI.newframe_pools(W.tk);P2=pools(W.tk,NF2);D=W.wD;sl=slice(CC[0]*CH,(CC[-1]+1)*CH)
    def put(nm,ids,ch,ap,hide,ref):out[nm]=dict(ids=np.asarray(ids[sl],np.int64),chunks=ch,hide=hide,ap=[ap[c] for c in CC],ref=ref)
    put('G1B',W.idsD,D['chunks'],W.apD,'R8b','second world, real tokens, every fact sentence hidden')
    put('G1O',W.idsD,D['chunks'],W.apD,'R8c','second world, real sentences (own index hidden)')
    put('G1N',alter(W,D,W.idsD,W.apD,'X2'),D['chunks'],W.apD,'R8c','second world, X2 rule (writing frames, first noun set)')
    put('G1L',alter(W,D,W.idsD,W.apD,'XL',P=P1),D['chunks'],W.apD,'R8c','second world, XL rule (the bank XLF wrote, first noun set)')
    nb,_=new_frames();vN,idsN,apN=restream(W,nb,'nouns');vO,idsO,apO=restream(W,nb,'real')
    put('G2N',idsN,vN['chunks'],apN,'R8c','second world re-streamed in 300 new narrative frames, first noun set')
    put('G2O',idsO,vO['chunks'],apO,'R8c','second world re-streamed in 300 new narrative frames, real second-world names / places')
    put('G2La',alter(W,D,W.idsD,W.apD,'XL',key='E59genctx|bank2',P=P1),D['chunks'],W.apD,'R8c','second world, second fixed ledger bank, first phrase list')
    put('G2Lb',alter(W,D,W.idsD,W.apD,'XL',key='E59genctx|bankNF2',P=P2),D['chunks'],W.apD,'R8c','second world, fixed ledger bank from the second phrase list NF2')
    return W,out
def forbidden(W):
    """experiment-world names / places that must not occur in a generalisation context: 32 facts' names and places, control names, never-exposed candidates"""
    w=W.w;words=[f['X'] for f in w['facts']]+[f['P'] for f in w['facts']]+[c['X'] for c in w['ctrl']]+list(w.get('unexposed',[]))+list(W.UX)
    return sorted(set(words))
def occurrences(ids,seqs):
    ids=np.asarray(ids);n=0
    for s in seqs:
        s=np.asarray(s);pos=np.where(ids[:len(ids)-len(s)+1]==s[0])[0];n+=sum(1 for q in pos if np.array_equal(ids[q:q+len(s)],s))
    return n
def leak(W,ctx):
    """-> (full-sequence occurrences of experiment names / places (must be 0), first-token occurrences of the 16 candidate places' leading-space first tokens)"""
    seqs=[W.t(' '+x) for x in forbidden(W)]+[W.t(x) for x in forbidden(W)];full=occurrences(ctx['ids'],seqs)
    cand=[W.t(' '+f['P'])[0] for f in W.w['facts'] if int(f['id'])<NREAD]+[W.t(' '+u)[0] for u in W.UX];first=int(np.isin(ctx['ids'],cand).sum());return full,first
def sent_grams(ids,ap_rows_per_chunk,offset_chunks):
    """per sentence: (set of 3-grams not touching a noun slot, slot-removed token tuple, fact) over the given chunks; ids = the stream the chunks index (chunk c at c*CH unless offset_chunks maps)"""
    out=[]
    for c,rows in zip(offset_chunks,ap_rows_per_chunk):
        for d in rows:
            a,b=d['span'];slot=set(d['name'])|set(d['place']);base=c*CH
            g={tuple(int(v) for v in ids[base+i:base+i+3]) for i in range(a,b-2) if not ({i,i+1,i+2}&slot)}
            lit=tuple(int(ids[base+i]) for i in range(a,b) if i not in slot);out.append((g,lit,int(d['fact'])))
    return out
def written_sets(W,kind,upto):
    """3-gram set and literal set of the fact sentences of the written view stream (kind X1 = real, X2, XL) over chunks 0..upto-1"""
    import e59_forminfo as FI
    key=('ws',kind)
    if not hasattr(W,'_ws'):W._ws={}
    if key not in W._ws:W._ws[key]=FI.build(W.w,W.ids0,W.tk,kind,W.enc)[0]
    st=W._ws[key];S=sent_grams(st,W.ap0[:upto],range(upto));G_=set();L_=set()
    for g,lit,_ in S:G_|=g;L_.add(lit)
    return G_,L_
VIEW={'V2F':'X1','V3F':'X1','X2F':'X2','XLF':'XL'}
def repetition(W,ctx,refs=None):
    """the three criteria for one context against every written view: {view: dict(tri_a, tri_b, lit_a, lit_b, full_tri_b)}; tri = mean share of seen 3-grams per sentence, lit = share of sentences whose slot-removed token sequence was written, full_tri_b = share of sentences with every 3-gram seen in chunks 0..119"""
    S=sent_grams(ctx['ids'],ctx['ap'],range(len(CC)));out={}
    for view in sorted(set(VIEW.values())) if refs is None else refs:
        A_=written_sets(W,view,128);B_=written_sets(W,view,120);ta=[];tb=[];la=[];lb=[];fb=[]
        for g,lit,_ in S:
            if g:ta.append(len(g&A_[0])/len(g));h=len(g&B_[0])/len(g);tb.append(h);fb.append(h==1)
            la.append(lit in A_[1]);lb.append(lit in B_[1])
        out[view]=dict(tri_a=float(np.mean(ta)),tri_b=float(np.mean(tb)),lit_a=float(np.mean(la)),lit_b=float(np.mean(lb)),full_tri_b=float(np.mean(fb)),n_sent=len(S))
    return out
def g0_contexts(W):
    """the stage 1 / 2 read contexts (chunks 120..127 of the experiment stream) for the same criteria"""
    import e59_forminfo as FI
    out={'R8c(real)':dict(ids=W.ids0[CC[0]*CH:(CC[-1]+1)*CH],ap=[W.ap0[c] for c in CC])}
    for kd in ('X2','XN','XF','XM','XL','XK','X3'):alt,_=FI.build(W.w,W.ids0,W.tk,kd,W.enc);out[kd]=dict(ids=alt[CC[0]*CH:(CC[-1]+1)*CH],ap=[W.ap0[c] for c in CC])
    return out
def selftest(seeds,outfile=None):
    import e59_forminfo as FI
    lines=[];pr=lambda *x:(print(*x,flush=True),lines.append(' '.join(str(y) for y in x)))
    nb,fr300=new_frames();assert len(set(nb))==300 and not set(nb)&set(fr300);import gen_world_ctl as G0
    ws=lambda x:{tuple(re.findall(r"[a-z']+",re.sub(r'\{\w+\}',' ',x).lower())[i:i+3]) for i in range(max(0,len(re.findall(r"[a-z']+",re.sub(r'\{\w+\}',' ',x).lower()))-2))}
    pr(f'new narrative frames: 300 distinct, none equal to a writing frame; 3-word sequences shared with the writing frames: {len(set().union(*map(ws,nb))&set().union(*map(ws,fr300)))} of {len(set().union(*map(ws,nb)))} (same parts, new combinations)')
    tkz=None
    for s in seeds:
        W,C=contexts(s);tkz=W.tk
        if tkz and s==seeds[0]:
            P1=FI.newframe_pools(W.tk);P2=pools(W.tk,NF2)
            for part in ('pre','mid','post'):assert {L:len(v) for L,v in P1[part].items()}=={L:len(v) for L,v in P2[part].items()},('NF2 phrase pool sizes per length differ',part)
            pr('NF2 pools: same number of phrases per token length as the first list (pre / mid / post)',[sum(len(v) for v in P2[p].values()) for p in ('pre','mid','post')])
        pr(f'seed {s}: experiment stream sha {W.sha} (unchanged with the second world built); second world seed {W.wD["seed"]}; renamed second-world words (were experiment names / places / candidates): {W.renamed}')
        for nm in GNAMES:
            c=C[nm];assert c['ids'].shape==(8*CH,) and len(c['chunks'])==128;full,first=leak(W,c);assert full==0,(nm,'an experiment-world name / place occurs in the context',full)
            nsent=sum(len(r) for r in c['ap']);rep=repetition(W,c)
            pr(f'  {nm:5s} sentences {nsent} hide {c["hide"]} | experiment names / places in it: {full} | tokens equal to a candidate place first token: {first} | '+' ; '.join(f'vs {v}: 3gram (a) {r["tri_a"]:.3f} (b) {r["tri_b"]:.3f} full(b) {r["full_tri_b"]:.3f} literal (a) {r["lit_a"]:.3f} (b) {r["lit_b"]:.3f}' for v,r in rep.items()))
        # the altered contexts change only fact-sentence tokens of the second world and keep its noun / place slots
        ins=np.zeros(8*CH,bool)
        for i,rows in enumerate(C['G1O']['ap']):
            for d in rows:ins[i*CH+d['span'][0]:i*CH+d['span'][1]]=True
        for nm in ('G1N','G1L','G2La','G2Lb'):d_=C[nm]['ids']!=C['G1O']['ids'];assert not d_[~ins].any() and d_[ins].mean()>0.1,nm
        assert np.array_equal(C['G1B']['ids'],C['G1O']['ids']);assert (C['G2La']['ids']!=C['G1L']['ids']).any() and (C['G2Lb']['ids']!=C['G2La']['ids']).any()
        assert all(len(set(d['fact'] for d in r))==32 for r in C['G2N']['ap']) and all(len(set(d['fact'] for d in r))==32 for r in C['G1O']['ap'])
        G0c=g0_contexts(W)
        for nm,c in G0c.items():rep=repetition(W,c);pr(f'  G0 {nm:9s} '+' ; '.join(f'vs {v}: 3gram (a) {r["tri_a"]:.3f} (b) {r["tri_b"]:.3f} full(b) {r["full_tri_b"]:.3f} literal (a) {r["lit_a"]:.3f} (b) {r["lit_b"]:.3f}' for v,r in rep.items()))
        k=125;d=C['G1O']['ap'][k-120][0];a,b=d['span']
        for nm in GNAMES:
            r0=C[nm]['ap'][k-120][0];pr(f'  example {nm}: {W.tk.decode(C[nm]["ids"][(k-120)*CH+r0["span"][0]:(k-120)*CH+r0["span"][1]].tolist())!r}')
    pr('e59_genctx selftest ok')
    if outfile:pathlib.Path(outfile).parent.mkdir(parents=True,exist_ok=True);open(outfile,'w').write('\n'.join(lines)+'\n')
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
    if '--selftest' in a:selftest([int(x) for x in g('--seeds','231').split(',')],g('--out'))
