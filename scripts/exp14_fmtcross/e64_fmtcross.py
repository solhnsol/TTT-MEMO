"""E2E 3B evaluation-format cross read on SAVED e128 final weights (Hans 12/29 22:03 KST "E2E 저장 가중치의 평가 형식 교차 실험을 최우선으로"; GPU; READ ONLY, no training, no state files written; NEW file, every existing script unchanged; implementation thread 12/29).
World = the U12 world of the seed (E2E 3B, 32 facts, 128 chunks, one sentence per fact per chunk, frame bank '300': every fact uses 128 distinct frames, every frame carries the occupation {o}). Read facts = the 16 read facts; candidates and gold = EXACTLY the R1 items (e59_kvpos2.items2: gold = index 0, 11 other exposed read-fact places, 4 never-exposed places), the same 16 candidates in every format.
FORMATS (one query = prefix text that ends right before the answer; the row is built as the R1 row: 48 filler tokens + '\\n\\n' + prefix + candidate, scored = summed log p of the candidate tokens; only the prefix changes between formats):
  R1   the 3 R1 question frames (gen_world_ctl.QFRAMES; frame 'own' = fact id mod 3 is the stored R1)                  [base]
  EX   Exact: 4 NAME-FIRST training sentences of the fact (the bank frame as it stood in the stream) cut right before the place; 2 with the occupation before the place and 2 without where the fact has them (seeded 'fmtx|seed|fact')  [base]
  PO   Paraphrase: 4 hand-written name-first frames NOT in the bank (no slotless 4-gram shared with the bank or the question frames) stating the trained relation (lived / resided / dwelt in, worked as the occupation)       [base]
  PN   Paraphrase without the occupation: PO with the occupation phrase removed (matched frame by frame)                     [aux]
  R1O  R1 with the occupation: the 3 question frames with ' the {o}' after the name                                         [aux]
  OCC  occupation only, NO name: 2 frames ('the {o}' + relation)                                                            [aux]
  stored per query: fact, format, frame id, prefix, tokens from the end of the name (and of the occupation) to the answer, occupation before the answer, exposure chunk of an EX sentence, number of candidates (of 16) whose fact has the same occupation.
CONTEXTS (both for every format, so that background and format can be separated):
  H  the R1 context: BOS + 8192-token neutral SQuAD tail (e55_run.out_tail_8192, no world name / place) in the 8192 SWA window, FIRST CONTEXT CHUNK HIDDEN from every question row (prefix and suffix layers; it still shapes the context states) -> every row sees context tokens 1024..8191 whatever its packing offset (uniform visibility; without it a row at packing offset o misses the first o context tokens)
  N  no background: the row alone (positions from 0, fresh suffix state), as packing.Packed.r0
  R1orig  stored-R1 reproduction only: the own-frame R1 rows through the UNCHANGED packing.Packed.r1 (no hiding), compared with the stored W0_R1 / dS1 of the source json
Weights: W0 (the base model) and every arm whose e128 final_state exists (json pattern per arm); frozen in every read.
  python3 e64_fmtcross.py --seed 231 --out O --srcs 'NAT=PATTERN,...' [--sets base|aux|all] [--verify] | --selftest | --rows-only --seed S"""
import sys,os,json,time,pathlib,argparse,random,re
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
NREAD=16;NEXP=12;NC=16;CH=1024
PO=['For many years {X} worked as {a_o} and resided in','It is said that {X}, the local {o}, made a home in','Old letters mention {X}, {a_o} who dwelt in','According to the parish book, {X} was employed as {a_o} in']
PN=['For many years {X} resided in','It is said that {X} made a home in','Old letters mention {X}, who dwelt in','According to the parish book, {X} was living in']
OCCF=['Everyone knew that the {o} lived in','The old {o} had a workshop in']
SETS={'base':('R1','EX','PO'),'aux':('PN','R1O','OCC','CF')}
def art(o):return ('an ' if o[0] in 'aeiou' else 'a ')+o
def slotless_grams(t,n=4):
    w=re.findall(r"[a-z']+",re.sub(r'\{[^}]*\}',' | ',t.lower()).replace('|',' SLOT '));return {tuple(w[i:i+n]) for i in range(len(w)-n+1) if 'slot' not in w[i:i+n]}
def novelty(bank,qframes,frames):
    B=set().union(*[slotless_grams(b) for b in bank]);Q=set().union(*[slotless_grams(q) for q in qframes]);return {f:sorted(' '.join(g) for g in slotless_grams(f)&(B|Q)) for f in frames}
def queries(w,qframes,seed,sets=('base',)):
    """pure python: the format queries of the 16 read facts (prefix text ends right before ' ' + place)"""
    bank=w['bank'];F={f['id']:f for f in w['facts']};fm=[s for k in sets for s in SETS[k]];out=[];occ16={f:F[f]['o'] for f in range(NREAD)};import collections as _c;occ32=_c.Counter(x['o'] for x in w['facts'])
    for f in range(NREAD):
        x=F[f];X=x['X'];o=x['o'];fill=lambda t:t.format(X=X,o=o,a_o=art(o))
        def add(fmt,fid,frame,**kw):
            cut=frame[:frame.find('{P}')].rstrip() if '{P}' in frame else frame;out.append(dict(fact=f,fmt=fmt,frame=fid,frame_text=frame,prefix=fill(cut),occ_before=('{o}' in cut or '{a_o}' in cut),**kw))
        if 'R1' in fm:
            for qi,q in enumerate(qframes):add('R1',qi,q,own=(qi==f%len(qframes)))
        if 'R1O' in fm:
            for qi,q in enumerate(qframes):add('R1O',qi,q.replace('{X}','{X} the {o}'),own=(qi==f%len(qframes)))
        if 'EX' in fm:
            nf=[(app,fi) for app,fi in enumerate(x['frames']) if bank[fi].find('{X}')<bank[fi].find('{P}')];r=random.Random(f'fmtx|{seed}|{f}')
            wo=[t for t in nf if ('{o}' in bank[t[1]][:bank[t[1]].find('{P}')] or '{a_o}' in bank[t[1]][:bank[t[1]].find('{P}')])];wn=[t for t in nf if t not in wo];r.shuffle(wo);r.shuffle(wn)
            pick=wo[:2]+wn[:2];rest=[t for t in wo[2:]+wn[2:]];r.shuffle(rest);pick+=rest[:4-len(pick)]
            for app,fi in sorted(pick):add('EX',int(fi),bank[fi],chunk=int(app))      # n = 1, p = 1: appearance app = chunk app
        if 'PO' in fm:
            for i,t in enumerate(PO):add('PO',i,t)
        if 'PN' in fm:
            for i,t in enumerate(PN):add('PN',i,t)
        if 'CF' in fm:      # name-occupation conflict: a PO frame with the occupation of ANOTHER read fact g whose occupation is unique among all 32 stream facts and differs from f's; g is one of f's 11 exposed wrong candidates (the name points to f's place, the occupation to g's)
            r=random.Random(f'kvpos2|{seed}|{f}');oth=[h for h in range(NREAD) if h!=f];r.shuffle(oth);cl=[f]+oth[:NEXP-1]
            el=[gg for gg in cl[1:] if occ32[F[gg]['o']]==1 and F[gg]['o']!=o];r2=random.Random(f'fmtcf|{seed}|{f}');r2.shuffle(el)
            for gg in el[:2]:
                og=F[gg]['o']
                for i in (0,2):
                    t=PO[i];cut=t[:t.find('{P}')].rstrip() if '{P}' in t else t;out.append(dict(fact=f,fmt='CF',frame=i,frame_text=t,prefix=cut.format(X=X,o=og,a_o=art(og)),occ_before=True,conflict_fact=gg,conflict_idx=cl.index(gg),conflict_occ=og))
        if 'OCC' in fm:
            for i,t in enumerate(OCCF):add('OCC',i,t)
    for q in out:q['n_same_occ_world16']=sum(1 for g in range(NREAD) if g!=q['fact'] and occ16[g]==occ16[q['fact']]);q['n_same_occ_world32']=occ32[occ16[q['fact']]]-1
    return out
def leak_check(w,qs,extra_places):
    """no place of the world (facts, decoys, unexposed, the 4 fresh candidates) in any prefix; the name precedes the answer in every format but OCC; no name in OCC"""
    pl=[x['P'] for x in w['facts']]+list(w.get('unexposed',[]))+[x['P'] for k in ('names','decoy') if k in w for x in w[k]['facts']]+list(extra_places);bad=[]
    for q in qs:
        X=[x for x in w['facts'] if x['id']==q['fact']][0]['X']
        if any(p in q['prefix'] for p in pl):bad.append(('place in prefix',q['fact'],q['fmt'],q['prefix']))
        if q['fmt']!='OCC' and X not in q['prefix']:bad.append(('name missing',q['fact'],q['fmt'],q['prefix']))
        if q['fmt']=='OCC' and any(x['X'] in q['prefix'] for x in w['facts']):bad.append(('name in OCC',q['fact'],q['prefix']))
    return bad
def distances(tk,qs,w):
    enc=lambda s:tk.encode(s,add_special_tokens=False).ids
    for q in qs:
        x=[y for y in w['facts'] if y['id']==q['fact']][0];full=len(enc('\n\n'+q['prefix']))
        i=q['prefix'].rfind(x['X']);q['dist_name']=None if i<0 or q['fmt']=='OCC' else full-len(enc('\n\n'+q['prefix'][:i+len(x['X'])]))
        j=q['prefix'].rfind(x['o']);q['dist_occ']=None if j<0 else full-len(enc('\n\n'+q['prefix'][:j+len(x['o'])]))
        q['prefix_tokens']=full-1
    return qs
def selftest():
    import gen_world_ctl as GW
    bank=GW.frame_bank('300',0,0,0)[0];nov=novelty(bank,GW.QFRAMES,PO+PN+OCCF);assert all(not v for v in nov.values()),nov
    rng=random.Random(0);facts=[dict(id=f,X=f'Nm{f}x',P=f'Pl{f}y',o=GW.OCC[f%len(GW.OCC)],frames=rng.sample(range(300),128)) for f in range(32)]
    w=dict(bank=bank,facts=facts,unexposed=['Uz1'])
    qs=queries(w,GW.QFRAMES,231,('base','aux'));from collections import Counter;c=Counter(q['fmt'] for q in qs)
    cf_n=c.pop('CF',0);assert c==Counter(R1=48,EX=64,PO=64,PN=64,R1O=48,OCC=32),c
    for q in qs:
        if q['fmt']=='CF':assert q['conflict_fact']!=q['fact'] and facts[q['conflict_fact']]['o'] in q['prefix'] and facts[q['fact']]['X'] in q['prefix'] and sum(1 for x in facts if x['o']==q['conflict_occ'])==1
    assert not leak_check(w,qs,['Fresh1']),leak_check(w,qs,['Fresh1'])[:3]
    for q in qs:
        if q['fmt']=='EX':
            fr=bank[q['frame']];assert facts[q['fact']]['frames'][q['chunk']]==q['frame'] and fr.find('{X}')<fr.find('{P}');full=fr.format(X=facts[q['fact']]['X'],P=facts[q['fact']]['P'],o=facts[q['fact']]['o'],a_o=art(facts[q['fact']]['o']));assert full.startswith(q['prefix']+' '+facts[q['fact']]['P']),(full,q['prefix'])
    ex=[q for q in qs if q['fmt']=='EX'];assert sum(q['occ_before'] for q in ex)>=len(ex)//4
    assert sum(1 for q in qs if q['fmt']=='R1' and q['own'])==16 and all(q['occ_before'] for q in qs if q['fmt'] in ('PO','R1O','OCC')) and not any(q['occ_before'] for q in qs if q['fmt'] in ('R1','PN'))
    print(f'e64_fmtcross selftest ok: formats {dict(c)} + CF {cf_n}; paraphrase / occupation frames share no slotless 4-gram with the 300-frame bank or the question frames; Exact = a name-first training frame of the fact cut before the place ({sum(q["occ_before"] for q in ex)}/{len(ex)} with the occupation before the place); no place / name leaks')
def rows_only(a):
    """CPU, no model: the queries of a real world with token distances, written to --out (or printed)"""
    import e55_run as R55,e57_syn_pass as SP,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,gen_world_ctl as GW
    U.install();seed=a.seed;enc,w,tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps={1,2,4,8,16,32,64,128},arms=['NAT']);UX=G.fresh_places(w,enc,4);tk=LP.tk_load()
    qs=distances(tk,queries(w,GW.QFRAMES,seed,('base','aux')),w);bad=leak_check(w,qs,UX);assert not bad,bad[:5]
    from collections import Counter,defaultdict
    print(f'seed {seed}: {len(qs)} queries {dict(Counter(q["fmt"] for q in qs))}; leak check ok')
    D=defaultdict(list)
    for q in qs:D[q['fmt']].append(q)
    for k,v in D.items():
        dn=[q['dist_name'] for q in v if q['dist_name'] is not None];print(f'  {k}: tokens name->answer mean {np.mean(dn) if dn else float("nan"):.1f} range {min(dn) if dn else "-"}-{max(dn) if dn else "-"}; occupation before answer {sum(q["occ_before"] for q in v)}/{len(v)}; prefix tokens mean {np.mean([q["prefix_tokens"] for q in v]):.1f}; example {v[0]["prefix"]!r}')
    if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True);json.dump(qs,open(pathlib.Path(a.out)/f'fmt_queries_s{seed}.json','w'),indent=0)
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,gen_world_ctl as GW,stage2
    from e59_kvpos2 import items2
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;t_all=time.monotonic()
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX)
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);assert G.NCAND==NC
    for f in range(NREAD):assert items[f]['fact']==f and items[f]['gold_idx']==0 and items[f]['cand_fact'][0]==f
    tkz=LP.tk_load();sets=('base','aux') if a.sets=='all' else (a.sets,);qs=distances(tkz,queries(w,GW.QFRAMES,seed,sets),w);bad=leak_check(w,qs,UX);assert not bad,bad[:5]
    slot=stage2.make_slot(rt.tok,None);rows=[]
    for q in qs:
        it=items[q['fact']]
        for c in it['cands']:ids,span=stage2.item_ids(rt.tok,slot,q['prefix'],c);rows.append((ids,(span[0]-1,span[1]-1)))
    for i,q in enumerate(qs):        # the own-frame R1 rows must be the stored R1 rows token for token
        if q['fmt']=='R1' and q['own']:assert all(rows[i*NC+j]==raw[q['fact']*NC+j] for j in range(NC)),('R1 row differs from the stored R1 row',q['fact'])
    out_tail=R55.out_tail_8192(LD,rt.tok,rt.bos,R55.forbid_list(w));TL=len(out_tail);assert TL==8192
    SWA=PS.SWA;_prev=SWA.sw_causal_mask
    def _mask2(self,chunk_id):
        m=_prev(self,chunk_id)
        if 'hide' in PS.PACK_SUF:h=PS.PACK_SUF['hide'];m=m&jnp.concatenate([~h,jnp.ones((self.mini_batch_size,self.mini_batch_size),bool)],axis=1)
        return m
    SWA.sw_causal_mask=_mask2
    Wsl=int(rt32.cfg.model.sliding_window_size);assert Wsl==TL
    FIRST=np.arange(TL)<CH;HIDE=jnp.asarray(np.broadcast_to(FIRST,(CH,TL)))
    @eqx.filter_jit
    def prefix_f(m,ids_,pos_,mask_):
        PS.PACK_PRE['mask']=mask_
        try:
            seq=Batch(input_ids=ids_,target_tokens=ids_,loss_masks=jnp.ones_like(ids_,dtype=bool),position_ids=pos_)
            return m.language_model.prefix_call(m.language_model.model.h.prefix_blocks,m.language_model.wte_call(ids_),PS._clone(rt32.state_prefix),seq).last_hidden_state
        finally:PS.PACK_PRE.clear()
    def mk_lp(hide):
        @eqx.filter_jit
        def lp(m,st,ids_,tg_,mk_,pref_,seg_,loc_):
            def one(i,t,k_,p,s,l):
                PS.PACK_SUF['seg']=s;PS.PACK_SUF['loc']=l
                if hide:PS.PACK_SUF['hide']=HIDE
                try:
                    r=m.language_model.suffix_call(prefix_outputs=p,state=st,seq=Batch(input_ids=i,target_tokens=t,loss_masks=k_))
                    lgt=r.logits.astype(jnp.float32);return jnp.take_along_axis(lgt,t[:,None],axis=-1)[:,0]-jax.nn.logsumexp(lgt,axis=-1)
                finally:PS.PACK_SUF.clear()
            return jax.vmap(one)(ids_,tg_,mk_,pref_,seg_,loc_)
        return lp
    LPH=mk_lp(True);LPN=mk_lp(False)
    class FmtReader:
        """packed rows read in context H (R1 SQuAD tail, first context chunk hidden from every row) and N (no context); hide_first=False = the stock R1 geometry (code-path check against packing.Packed.r1)"""
        def __init__(self,rows_,hide_first=True,ctxs=('H','N')):
            GP=2;self.GP=GP;self.ctxs=ctxs;self.hide_first=hide_first;self.chunks,self.where=PS.pack_rows(rows_,CH);n=len(self.chunks);pad=(-n)%GP
            ids=np.stack([c[0] for c in self.chunks]+[self.chunks[-1][0]]*pad);seg=np.stack([c[1] for c in self.chunks]+[self.chunks[-1][1]]*pad);loc=np.stack([c[2] for c in self.chunks]+[self.chunks[-1][2]]*pad)
            self.ids=jnp.asarray(ids);self.seg=jnp.asarray(seg);self.loc=jnp.asarray(loc);self.nchunk=n
            with rt32.mesh,jax.default_matmul_precision('highest'):
                self.T=LD._TailCtx(rt32,list(out_tail));pH=[];pN=[]
                for j in range(ids.shape[0]):
                    sj,lj=seg[j],loc[j]
                    if 'N' in ctxs:pN.append(prefix_f(rt32.base,jnp.asarray(ids[j]),jnp.asarray(lj),jnp.asarray(PS.prefix_mask(sj,Wsl))))
                    if 'H' in ctxs:
                        full=np.concatenate([np.asarray(out_tail,np.int32),ids[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);mk=PS.prefix_mask(np.concatenate([np.full(TL,-2,np.int32),sj]),Wsl)
                        if hide_first:mk[TL:,:CH]=False
                        pH.append(prefix_f(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))[TL:])
                self.pref={'H':jnp.stack(pH) if pH else None,'N':jnp.stack(pN) if pN else None};seqs=[rt32.seq(list(x)) for x in ids]
                self.tg=jnp.stack([q.target_tokens for q in seqs]);self.mk=jnp.stack([q.loss_masks for q in seqs]);jax.block_until_ready(self.tg)
        def _score(self,fn,m,st,pref):
            out=[]
            for g in range(0,self.ids.shape[0],self.GP):out.append(np.asarray(fn(m,st,self.ids[g:g+self.GP],self.tg[g:g+self.GP],self.mk[g:g+self.GP],pref[g:g+self.GP],self.seg[g:g+self.GP],self.loc[g:g+self.GP])))
            lp=np.concatenate(out);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in self.where])
        def score(self,m32):
            res={}
            with rt32.mesh,jax.default_matmul_precision('highest'):
                if 'H' in self.ctxs:
                    st=PS._clone(rt32.state_suffix)
                    for j in range(TL//CH):st,_=rt32.chunk_logp(m32,st,rt32.chunk(self.T._tail_seq,j),self.T._tail_pref[j*CH:(j+1)*CH])
                    res['H']=self._score(LPH if self.hide_first else LPN,m32,st,self.pref['H'])
                if 'N' in self.ctxs:res['N']=self._score(LPN,m32,PS._clone(rt32.state_suffix),self.pref['N'])
            return res
    def r1orig(m32,PK=None):
        PK=PK or PKget()
        with jax.default_matmul_precision('highest'):return np.asarray(PK.r1(m32)).reshape(NIT,NC)[:NREAD]
    W0_32=rd.to_fp32(rt.base)
    def load(pat,arm):
        p=ROOT/pat.format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');return None,None
        sj=json.load(open(p))
        if arm not in sj['arms'] or 'final_state' not in sj['arms'][arm]['reads'].get('128',{}):lg(f'seed {seed} {arm}: no e128 final_state in {p}, skipped');return None,None
        r=sj['arms'][arm]['reads']['128'];fs=r['final_state'];sf=pathlib.Path(fs['_file']);sf=sf if sf.is_absolute() else ROOT/sf;sf=pathlib.Path(os.path.normpath(sf));assert sf.exists(),('state file not found',fs['_file'],sf)
        return rd.load_state(sf,fs['_hash']),dict(json=str(p),state=str(sf),hash=fs['_hash'],stored_dS1=r['dS1'],stored_W0_R1=sj['W0_R1'])
    raw_own=[raw[f*NC+j] for f in range(NREAD) for j in range(NC)];NIT=len(items)      # Packed.r1 runs on ALL stored rows (as the stored read: the same packing offsets), the first 16 items are kept
    PKC={}
    def PKget():
        if 'pk' not in PKC:
            with rt32.mesh,jax.default_matmul_precision('highest'):PKC['pk']=PS.Packed(LD._TailCtx(rt32,list(out_tail)),raw,GP=2)
        return PKC['pk']
    if a.verify:
        # (1) stock geometry through FmtReader (hide_first False, context H) = packing.Packed.r1 on the own-frame R1 rows (code path); (2) the stored W0_R1 and (if a source is given) the stored dS1 are reproduced by Packed.r1; (3) the hidden-first and no-context reads of the same rows are reported; timing of a full read
        V={};ok=True;t0=time.monotonic();NV=a.vfacts
        if NV<NREAD:      # CPU check: only the first NV items (no stored comparison: the stored read packs all items)
            raw_own=raw_own[:NV*NC]
            with rt32.mesh,jax.default_matmul_precision('highest'):PKv=PS.Packed(LD._TailCtx(rt32,list(out_tail)),raw_own,GP=2)
            def ref_of(m32):
                with jax.default_matmul_precision('highest'):return np.asarray(PKv.r1(m32)).reshape(NV,NC)
        else:ref_of=lambda m32:r1orig(m32)
        ref=ref_of(W0_32);V['Packed.r1 W0 vs stored W0_R1 (max abs)']=None
        FR0=FmtReader(raw_own,hide_first=False,ctxs=('H',));s0=FR0.score(W0_32)['H'].reshape(NV,NC);V['FmtReader (stock geometry) vs Packed.r1, W0 (max abs)']=float(np.abs(s0-ref).max());ok&=V['FmtReader (stock geometry) vs Packed.r1, W0 (max abs)']<a.tol_eq;del FR0
        srcs={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',') if x}
        for arm,pat in (list(srcs.items())[:1] if NV==NREAD else []):
            m,info=load(pat,arm)
            if m is None:continue
            m32=rd.to_fp32(m);V['Packed.r1 W0 vs stored W0_R1 (max abs)']=float(np.abs(ref-np.asarray(info['stored_W0_R1'])).max());d=r1orig(m32)-ref;V[f'Packed.r1 {arm} dS1 vs stored dS1 (max abs; mean |stored|)']=[float(np.abs(d-np.asarray(info['stored_dS1'])).max()),float(np.abs(np.asarray(info['stored_dS1'])).mean())]
            ok&=V['Packed.r1 W0 vs stored W0_R1 (max abs)']<a.tol_store and V[f'Packed.r1 {arm} dS1 vs stored dS1 (max abs; mean |stored|)'][0]<a.tol_store;del m,m32
        V['own-frame R1 rows, W0: hidden-first context H vs stock R1 (max abs; mean abs)']=None
        FR1=FmtReader(raw_own);s1=FR1.score(W0_32);V['own-frame R1 rows, W0: hidden-first context H vs stock R1 (max abs; mean abs)']=[float(np.abs(s1['H'].reshape(NV,NC)-ref).max()),float(np.abs(s1['H'].reshape(NV,NC)-ref).mean())];V['own-frame R1 rows, W0: no context N vs stock R1 (mean abs)']=float(np.abs(s1['N'].reshape(NV,NC)-ref).mean())
        # uniform visibility: the same rows in another packing order give the same H scores
        perm=list(range(len(raw_own)))[::-1];FR2=FmtReader([raw_own[i] for i in perm]);s2=FR2.score(W0_32);back=np.empty(len(perm));back[perm]=s2['H'];V['H: same rows, reversed packing order (max abs; must be ~0)']=float(np.abs(back-s1['H']).max());ok&=V['H: same rows, reversed packing order (max abs; must be ~0)']<a.tol_eq;del FR1,FR2
        if NV==NREAD or a.vtime:
            t1=time.monotonic();FR=FmtReader(rows);tb=time.monotonic()-t1;t1=time.monotonic();FR.score(W0_32);ts=time.monotonic()-t1;V['full query set: rows / packed chunks / build s / one weight set scored s']=[len(rows),FR.nchunk,round(tb,1),round(ts,1)]
        for k_,v in V.items():lg(' ',k_,':',v)
        if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True);json.dump(dict(seed=seed,results=V,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'fmtcross_verify_s{seed}.json','w'),default=float)
        lg('FMTCROSS VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);fn=out/f'fmtcross_{a.sets}_s{seed}.json';srcs={x.split('=')[0]:x.split('=')[1] for x in a.srcs.split(',') if x}
    t0=time.monotonic();FR=FmtReader(rows);lg(f'seed {seed}: {len(qs)} queries, {len(rows)} rows, {FR.nchunk} packed chunks, contexts built {time.monotonic()-t0:.0f}s')
    RES=dict(seed=seed,sets=a.sets,queries=qs,cand_fact=[items[f]['cand_fact'] for f in range(NREAD)],cand_exposed=items[0]['cand_exposed'],cands=[items[f]['cands'] for f in range(NREAD)],occupation=[[x['o'] for x in w['facts'] if x['id']==g][0] for g in range(32)],
             contexts={'H':'BOS + 8192 SQuAD tokens, first 1024 hidden from the rows','N':'no context'},scores={},r1orig={},sources={},args=vars(a))
    def put(nm,m32,info=None):
        t1=time.monotonic();s=FR.score(m32);RES['scores'][nm]={k:s[k].reshape(len(qs),NC).tolist() for k in s};RES['r1orig'][nm]=r1orig(m32).tolist()
        if info:RES['sources'][nm]={k:v for k,v in info.items() if not k.startswith('stored')};RES['sources'][nm]['r1orig_vs_stored_dS1_maxabs']=float(np.abs(np.asarray(RES['r1orig'][nm])-np.asarray(RES['r1orig']['W0'])-np.asarray(info['stored_dS1'])).max())
        lg(f'seed {seed} {nm}: scored {time.monotonic()-t1:.0f}s'+(f' | R1orig vs stored dS1 max abs {RES["sources"][nm]["r1orig_vs_stored_dS1_maxabs"]:.4f}' if info else ''));json.dump(RES,open(fn,'w'))
    put('W0',W0_32)
    for arm,pat in srcs.items():
        m,info=load(pat,arm)
        if m is None:RES['sources'][arm]='missing';continue
        m32=rd.to_fp32(m);put(arm,m32,info);del m,m32
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--srcs',default='');ap_.add_argument('--sets',default='base',choices=['base','aux','all']);ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--rows-only',action='store_true');ap_.add_argument('--verify',action='store_true');ap_.add_argument('--vfacts',type=int,default=16);ap_.add_argument('--vtime',action='store_true');ap_.add_argument('--tol-eq',type=float,default=0.05);ap_.add_argument('--tol-store',type=float,default=0.05);a=ap_.parse_args()
    selftest() if a.selftest else rows_only(a) if a.rows_only else run(a)
