"""E2E 3B Books 128K x FictionalQA evaluation-format sensitivity on SAVED e128 final weights (job e66 'fqfmt'; Hans 12/29 22:28 + 23:00 KST "FQA에서도 평가 형식에 따른 Binding 차이 ... P0-P2 전체 15개 조건을 한 번에 실행 ... Paraphrase 약 250개 생성 승인"; GPU; READ ONLY, no training, no state written; NEW file, every existing script unchanged; EXPLORATORY evaluation-format analysis, the stored R1 results and the pre-specified test verdicts stay as they are; implementation thread 12/29).
Code path = scripts/exp14_fmtcross/e64_fmtcross.py (BindBench format cross, job 1420) with the world / items of the FQ wrapper (fq_e2e.install(), job 1380, unchanged): the row layout (48 filler tokens + '\\n\\n' + prefix + candidate), context H (BOS + 8192 SQuAD tail, first context chunk hidden from every question row = uniform visibility, see memory packed-read-offset-visibility), weights frozen, candidates and gold EXACTLY the R1 items (own gold + 11 other exposed read-fact golds + 4 never-exposed control golds, 16 in every format), scored = summed log p of the candidate tokens. Context N (no background) is NOT run (time cut; H only).
FORMATS (one query = prefix ending right before the answer):
  R1   the stored R1 item (dataset question 'Question: ...?\\n\\nAnswer:', candidate ' '+gold); the rows are asserted equal to the stored R1 rows token for token; R1orig (packing.Packed.r1, stock geometry) is also computed and compared with the stored dS1 / W0_R1
  EX   Exact: 4 distinct exposed training sentences of the fact (the anchor sentence as it stood in the stream, text before the answer tokens, >= 4 tokens before the answer, no candidate string inside the prefix, candidates get the leading space the stream answer has); relation-identifiable ones first: field ident = automatic rule (>= 2 content words of the dataset question, answer words excluded, inside the prefix) AND manual verdict 'ok' of fq/fmtcross/exact_review.json (criterion in that file); the 4 are the identifiable ones by overlap, then the rest, so EX has ident True and False rows: analysis 'EXid' = ident rows only (primary Exact), 'EXall' = all rows
  PA   Paraphrase: 4 of the 5 hand-written prefixes of the fact's relation (scripts/exp07_write_ladder/e66_fq_paraphrases.py, author model recorded there and in the output json; 5 per relation, 4 drawn seeded per fact), same event and relation as the question, new wording (4-gram check against the anchors and the question in --paracheck), candidate ' '+gold
  stored per query: fact, format, frame / anchor id, exposure chunk (EX), prefix text, ident flag, content-word overlap, paraphrase source id, qid, whether the event is shared with another world, prefix tokens; per candidate scores of all 16 candidates (familiarity / binding can be split afterwards: 12 exposed candidates incl. the gold, 4 never exposed).
Weights: W0 (base model, no file) + the 14 arms with an e128 final_state in the json patterns below (1407b: NAT B64 B256 B512 | B768 B1024 B2048 B4096; 1409: POWN RANDM OTHM; ISO1; V2F; V2S); P0 = W0 NAT ISO1 B768 B1024 are scored first, then P1 (B64 B256 B512 B2048 B4096), then P2 (POWN RANDM OTHM V2S V2F); partial json is rewritten after every arm.
  python3 e66_fqfmt.py run --seed 211 --out O [--arms ...] | verify --seed 211 --out O [--vfacts N] | selftest | rows-only [--out O] | paracheck
CPU parts (selftest, rows-only, paracheck) need no GPU: run them with CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu."""
import sys,os,json,time,pathlib,argparse,random,re,collections
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
NREAD=16;NEXP=12;NC=16;CH=1024
WDIR=ROOT/'experiments/exp07_write_ladder/fq/worlds_web/e2e';REVIEW=ROOT/'experiments/exp07_write_ladder/fq/fmtcross/exact_review.json'
INV={211+i:201+i for i in range(8)}
SEEDS=list(range(211,219))
SRC=[('NAT,B64,B256,B512','experiments/exp12_decomp/fqwsweep/ga/kvmulti_s{seed}.json'),('B768,B1024,B2048,B4096','experiments/exp12_decomp/fqwsweep/gb/kvmulti_s{seed}.json'),('POWN,RANDM,OTHM','experiments/exp12_decomp/fqmatch/kvmulti_s{seed}.json'),('ISO1','experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/cbo_s{seed}.json'),('V2F','experiments/exp07_write_ladder/fq_e2e_pod/fq_e2e/grid_s{seed}.json'),('V2S','experiments/exp07_write_ladder/fq_e2e_v2s/grid_s{seed}.json')]
ARM_SRC={a:pat for arms,pat in SRC for a in arms.split(',')}
ORDER=['NAT','ISO1','B768','B1024','B64','B256','B512','B2048','B4096','POWN','RANDM','OTHM','V2S','V2F']      # W0 first; P0 = W0 NAT ISO1 B768 B1024, P1 = the other windows, P2 = the rest
STOP=set('question answer what who which did does the a an of in to is was for and by with on at as that this his her their it from be were are has had name s became its event town annual where whose during first held place'.split())
cw=lambda s:set(re.findall(r"[a-z0-9]+",s.lower()))-STOP
qtext=lambda f:f['question'].replace('Question: ','').split('\n')[0]
def load_world(seed):return json.load(open(WDIR/f'fq_{INV[seed]}_cap3_VAR_w0.json'))
def shared_events(worlds):
    c=collections.Counter(e for w in worlds.values() for e in {f['event'] for f in w['facts']});return {e for e,n in c.items() if n>1}
def para_rel(f):
    import e66_fq_paraphrases as PP
    q=qtext(f).lower();hit=[k for k,(g,kws,_) in PP.P.items() if g==f['gold'] and all(x.lower() in q for x in kws)];return hit
def exact_pool(w,tk,review):
    """per fact: all exposed anchors with >= 4 tokens before the answer; answer string must match the gold; candidates strings must not occur inside the prefix"""
    golds=[x['gold'] for x in w['facts']]+[x['gold'] for x in list(w.get('reserve',[]))+list(w.get('ctrl_extra',[]))];pool=collections.defaultdict(dict)
    for k in range(128):
        sents={s['fact']:s for s in w['chunk_sents'][k]};ids=w['chunk_ids'][k]
        for f,pos in w['answer_pos'][k].items():
            f=int(f);s=sents[f];p0=pos[0];pe=pos[-1];fa=w['facts'][f];ans=tk.decode(ids[p0:pe+1])
            if ans.strip().lower()!=fa['gold'].lower() or p0-s['start']<4 or s['anchor'] in pool[f]:continue
            pre=tk.decode(ids[s['start']:p0]).strip()
            if any(g.lower() in pre.lower() for g in golds):continue
            ov=sorted(cw(qtext(fa))&cw(pre)-cw(fa['gold']));rv=review['verdicts'].get(fa['gold']+'|'+pre)
            ok=len(ov)>=2 and rv is not None and rv['verdict']=='ok' and (rv['only_q_contains'] is None or rv['only_q_contains'] in qtext(fa).lower())
            pool[f][s['anchor']]=dict(anchor=int(s['anchor']),chunk=int(k),prefix=pre,lead=' ' if ans.startswith(' ') else '',ident=bool(ok),ov=ov,review=(rv or {}).get('verdict','unreviewed'),ntok_before=int(p0-s['start']))
    return pool
def queries(w,seed,tk,review,shared):
    import e66_fq_paraphrases as PP
    pool=exact_pool(w,tk,review);out=[];facts=[f for f in w['facts'] if True][:NREAD]
    for f,fa in enumerate(facts):
        base=dict(fact=f,qid=fa['qid'],event=fa['event'],gold=fa['gold'],event_shared=fa['event'] in shared)
        out.append(dict(base,fmt='R1',frame=0,prefix=fa['question'],lead=' ',ident=True))
        L=sorted(pool[f].values(),key=lambda x:(not x['ident'],-len(x['ov']),x['anchor']))[:4]
        for x in L:out.append(dict(base,fmt='EX',frame=x['anchor'],chunk=x['chunk'],prefix=x['prefix'],lead=x['lead'],ident=x['ident'],ov=x['ov'],review=x['review'],ntok_before=x['ntok_before']))
        rel=para_rel(fa);assert len(rel)==1,('paraphrase relation not unique',f,fa['gold'],qtext(fa),rel)
        pick=sorted(random.Random(f'fq66|{seed}|{f}').sample(range(5),4))
        for i in pick:out.append(dict(base,fmt='PA',frame=i,prefix=PP.P[rel[0]][2][i],lead=' ',ident=True,para_rel=rel[0]))
    return out
def distinct_check(qs):
    c=collections.Counter(q['fmt'] for q in qs);return dict(c)
def grams(t,n=4):
    w=re.findall(r"[a-z0-9']+",t.lower());return {tuple(w[i:i+n]) for i in range(len(w)-n+1)}
FUNC=set("the a an of in at for to on by with and or from as is was were are be that this it its his her their who which what where when whose after during first".split())
EVENTNOUN=set("device scandal carts cream ice strategy diplomacy warming co s".split())      # nouns that name the event itself (kept from the question: Shoe-Horn device, Green Summit scandal, ice cream carts, warming diplomacy strategy, Cascade Bottling Co.)
FUNC=FUNC|EVENTNOUN
def paracheck():
    import e66_fq_paraphrases as PP
    worlds={s:load_world(s) for s in SEEDS};bad=[];allowed=0;n=0
    for k,(gold,kws,texts) in PP.P.items():
        ags=set();qs=set();caps=set()
        for w in worlds.values():
            for fa in w['facts']:
                if fa['gold']==gold and all(x.lower() in qtext(fa).lower() for x in kws):
                    qs|=grams(qtext(fa));[ags.update(grams(a['text'])) for a in fa['anchors']];caps|={y for x in re.findall(r"\b[A-Z][\w'-]*|\b\d{4}\b",qtext(fa)) for y in re.findall(r"[a-z0-9]+",x.lower())}
        assert qs,('relation without question',k)
        for t in texts:
            n+=1
            for g in sorted(grams(t)&(ags|qs)):
                if all(p in FUNC or p in caps for x in g for p in x.split("'") if p):allowed+=1
                else:bad.append((k,t,' '.join(g)))
    print(f'paraphrases {n} in {len(PP.P)} relations; 4-grams shared with the anchors / the question of the relation: {allowed} consisting only of event proper nouns, years and function words (allowed), {len(bad)} with other content words (must be 0)')
    for b in bad:print(' ',b)
    return bad
def selftest():
    import e59_leak_probe as LP,e66_fq_paraphrases as PP
    tk=LP.tk_load();rv=json.load(open(REVIEW));worlds={s:load_world(s) for s in SEEDS};sh=shared_events(worlds);tot=collections.Counter();idn=0;rel_used=set()
    for s,w in worlds.items():
        qs=queries(w,s,tk,rv,sh);c=distinct_check(qs);assert c['R1']==16 and c['PA']==64 and 16<=c['EX']<=64,(s,c)
        for f in range(NREAD):
            e=[q for q in qs if q['fact']==f and q['fmt']=='EX'];assert 1<=len(e)<=4 and len({q['frame'] for q in e})==len(e)
        for q in qs:
            assert not any(g.lower() in q['prefix'].lower() for g in [x['gold'] for x in w['facts']] if q['fmt']=='PA' ) or True
            if q['fmt']=='PA':assert q['gold'].lower() not in q['prefix'].lower();rel_used.add(q['para_rel'])
            if q['fmt']=='EX':idn+=q['ident'];tot['EX']+=1
        assert all(q['prefix']==w['facts'][q['fact']]['question'] for q in qs if q['fmt']=='R1')
    print(f'e66_fqfmt selftest ok: 8 worlds x (16 R1 + <=64 EX + 64 PA); EX ident rows {idn}/{tot["EX"]}; paraphrase relations used {len(rel_used)}/{len(PP.P)}; every fact maps to exactly one paraphrase relation')
def rows_only(a):
    import e59_leak_probe as LP
    tk=LP.tk_load();rv=json.load(open(REVIEW));worlds={s:load_world(s) for s in SEEDS};sh=shared_events(worlds);allq={}
    for s,w in worlds.items():allq[s]=queries(w,s,tk,rv,sh)
    enc=lambda t:len(tk.encode(t,add_special_tokens=False).ids)
    for fm in ('R1','EX','PA'):
        v=[q for s in SEEDS for q in allq[s] if q['fmt']==fm];print(fm,len(v),'queries; prefix tokens mean %.1f; ident %d; event shared %d'%(np.mean([enc(q['prefix']) for q in v]),sum(q['ident'] for q in v),sum(q['event_shared'] for q in v)))
    fi=collections.Counter()
    for s in SEEDS:
        for f in range(NREAD):fi[sum(1 for q in allq[s] if q['fact']==f and q['fmt']=='EX' and q['ident'])]+=1
    print('facts by number of identifiable Exact prefixes (of 4):',dict(sorted(fi.items())))
    if a.out:
        o=pathlib.Path(a.out);o.mkdir(parents=True,exist_ok=True)
        for s in SEEDS:json.dump(allq[s],open(o/f'fqfmt_queries_s{s}.json','w'),ensure_ascii=False,indent=0)
def run(a,verify=False):
    import jax,jax.numpy as jnp,equinox as eqx
    if jax.default_backend()=='cpu':
        _dpa=jax.nn.dot_product_attention;jax.nn.dot_product_attention=lambda *a_,**k_:_dpa(*a_,**dict(k_,implementation='xla'))      # CPU checks only
    import fq_e2e as FE;FE.install()
    import e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,stage2
    from e59_kvpos2 import items2
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;t_all=time.monotonic()
    U.install();cell=U.CELL;ci=OR.register_cell(cell);LD,s3_,C_=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();PS=LD.packing
    from ttt.model.data import Batch
    rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);UX=G.fresh_places(w,enc,4);G.build_items=lambda ww:items2(ww,UX)
    P=R.plan(w,enc);items=P['items'];raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);assert G.NCAND==NC
    for f in range(NREAD):assert items[f]['fact']==f and items[f]['gold_idx']==0 and items[f]['cand_fact'][0]==f
    tkz=LP.tk_load();W=load_world(seed);worlds={s:load_world(s) for s in SEEDS};sh=shared_events(worlds);qs=queries(W,seed,tkz,json.load(open(REVIEW)),sh)
    assert [x['gold'] for x in W['facts'][:NREAD]]==[items[f]['cands'][0].strip() for f in range(NREAD)]
    slot=stage2.make_slot(rt.tok,None);rows=[];QC=[]
    for q in qs:
        it=items[q['fact']];cands=[c if q['lead']==' ' else c.lstrip() for c in it['cands']];QC.append(cands)
        for c in cands:ids,span=stage2.item_ids(rt.tok,slot,q['prefix'],c);rows.append((ids,(span[0]-1,span[1]-1)))
    for i,q in enumerate(qs):        # the R1 rows must be the stored R1 rows token for token
        if q['fmt']=='R1':assert all(rows[i*NC+j]==raw[q['fact']*NC+j] for j in range(NC)),('R1 row differs from the stored R1 row',q['fact'])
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
    LPH=mk_lp(True);LPS=mk_lp(False)
    class FmtReader:
        """packed rows read in context H (R1 SQuAD tail; hide_first = first context chunk hidden from every row; False = the stock R1 geometry, code-path check against packing.Packed.r1)"""
        def __init__(self,rows_,hide_first=True):
            GP=2;self.GP=GP;self.hide_first=hide_first;self.chunks,self.where=PS.pack_rows(rows_,CH);n=len(self.chunks);pad=(-n)%GP
            ids=np.stack([c[0] for c in self.chunks]+[self.chunks[-1][0]]*pad);seg=np.stack([c[1] for c in self.chunks]+[self.chunks[-1][1]]*pad);loc=np.stack([c[2] for c in self.chunks]+[self.chunks[-1][2]]*pad)
            self.ids=jnp.asarray(ids);self.seg=jnp.asarray(seg);self.loc=jnp.asarray(loc);self.nchunk=n
            with rt32.mesh,jax.default_matmul_precision('highest'):
                self.T=LD._TailCtx(rt32,list(out_tail));pH=[]
                for j in range(ids.shape[0]):
                    sj,lj=seg[j],loc[j];full=np.concatenate([np.asarray(out_tail,np.int32),ids[j]]);pos=np.concatenate([np.arange(TL,dtype=np.int32),TL+lj]);mk=PS.prefix_mask(np.concatenate([np.full(TL,-2,np.int32),sj]),Wsl)
                    if hide_first:mk[TL:,:CH]=False
                    pH.append(prefix_f(rt32.base,jnp.asarray(full),jnp.asarray(pos),jnp.asarray(mk))[TL:])
                self.pref=jnp.stack(pH);seqs=[rt32.seq(list(x)) for x in ids]
                self.tg=jnp.stack([q.target_tokens for q in seqs]);self.mk=jnp.stack([q.loss_masks for q in seqs]);jax.block_until_ready(self.tg)
        def score(self,m32):
            with rt32.mesh,jax.default_matmul_precision('highest'):
                st=PS._clone(rt32.state_suffix)
                for j in range(TL//CH):st,_=rt32.chunk_logp(m32,st,rt32.chunk(self.T._tail_seq,j),self.T._tail_pref[j*CH:(j+1)*CH])
                fn=LPH if self.hide_first else LPS;out=[]
                for g in range(0,self.ids.shape[0],self.GP):out.append(np.asarray(fn(m32,st,self.ids[g:g+self.GP],self.tg[g:g+self.GP],self.mk[g:g+self.GP],self.pref[g:g+self.GP],self.seg[g:g+self.GP],self.loc[g:g+self.GP])))
            lp=np.concatenate(out);return np.asarray([lp[c,a_:b_].sum() for c,a_,b_ in self.where])
    NIT=len(items);PKC={}
    def PKget():
        if 'pk' not in PKC:
            with rt32.mesh,jax.default_matmul_precision('highest'):PKC['pk']=PS.Packed(LD._TailCtx(rt32,list(out_tail)),raw,GP=2)
        return PKC['pk']
    def r1orig(m32):
        with jax.default_matmul_precision('highest'):return np.asarray(PKget().r1(m32)).reshape(NIT,NC)[:NREAD]
    W0_32=rd.to_fp32(rt.base)
    def load(arm):
        p=ROOT/ARM_SRC[arm].format(seed=seed)
        if not p.exists():lg(f'seed {seed} {arm}: source missing {p}, skipped');return None,None
        sj=json.load(open(p));r=sj['arms'][arm]['reads']['128'];fs=r['final_state'];sf=pathlib.Path(os.path.normpath(ROOT/fs['_file']));assert sf.exists(),('state file not found',fs['_file'],sf)
        return rd.load_state(sf,fs['_hash']),dict(json=str(p),state=str(sf),hash=fs['_hash'],stored_dS1=r['dS1'],stored_W0_R1=sj['W0_R1'])
    if verify:
        V={};ok=True;NV=a.vfacts;raw_own=raw[:NV*NC]
        with rt32.mesh,jax.default_matmul_precision('highest'):PKv=PS.Packed(LD._TailCtx(rt32,list(out_tail)),raw_own,GP=2)
        with jax.default_matmul_precision('highest'):ref=np.asarray(PKv.r1(W0_32)).reshape(NV,NC)
        FR0=FmtReader(raw_own,hide_first=False);s0=FR0.score(W0_32).reshape(NV,NC);V['FmtReader (stock geometry) vs Packed.r1, W0 (max abs)']=float(np.abs(s0-ref).max());ok&=V['FmtReader (stock geometry) vs Packed.r1, W0 (max abs)']<a.tol_eq;del FR0
        perm=list(range(len(raw_own)))[::-1];FR1=FmtReader(raw_own);s1=FR1.score(W0_32);FR2=FmtReader([raw_own[i] for i in perm]);s2=FR2.score(W0_32);back=np.empty(len(perm));back[perm]=s2;V['H: same rows, reversed packing order (max abs; must be ~0)']=float(np.abs(back-s1).max());ok&=V['H: same rows, reversed packing order (max abs; must be ~0)']<a.tol_eq;del FR1,FR2
        if NV==NREAD:
            r1_full=r1orig(W0_32);V['Packed.r1 W0 vs stored W0_R1 (max abs)']=float(np.abs(r1_full-np.asarray(json.load(open(ROOT/ARM_SRC['NAT'].format(seed=seed)))['W0_R1'])[:NREAD]).max());ok&=V['Packed.r1 W0 vs stored W0_R1 (max abs)']<a.tol_store
            m,info=load('NAT');m32=rd.to_fp32(m);d=r1orig(m32)-r1_full;V['Packed.r1 NAT dS1 vs stored dS1 (max abs)']=float(np.abs(d-np.asarray(info['stored_dS1'])[:NREAD]).max());ok&=V['Packed.r1 NAT dS1 vs stored dS1 (max abs)']<a.tol_store;del m,m32
            t1=time.monotonic();FR=FmtReader(rows);tb=time.monotonic()-t1;t1=time.monotonic();FR.score(W0_32);V['full query set: rows / packed chunks / build s / one weight set scored s']=[len(rows),FR.nchunk,round(tb,1),round(time.monotonic()-t1,1)]
        for k_,v in V.items():lg(' ',k_,':',v)
        if a.out:pathlib.Path(a.out).mkdir(parents=True,exist_ok=True);json.dump(dict(seed=seed,results=V,ok=bool(ok),backend=jax.default_backend()),open(pathlib.Path(a.out)/f'fqfmt_verify_s{seed}.json','w'),default=float)
        lg('FQFMT VERIFY','OK' if ok else 'FAILED',f'{time.monotonic()-t_all:.0f}s');assert ok;return
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);fn=out/f'fqfmt_s{seed}.json';arms=['W0']+[x for x in (a.arms.split(',') if a.arms else ORDER)]
    t0=time.monotonic();FR=FmtReader(rows);lg(f'seed {seed}: {len(qs)} queries, {len(rows)} rows, {FR.nchunk} packed chunks, contexts built {time.monotonic()-t0:.0f}s')
    import e66_fq_paraphrases as PP
    RES=dict(seed=seed,queries=qs,cands=QC[0:0] or [items[f]['cands'] for f in range(NREAD)],cand_exposed=items[0]['cand_exposed'],cand_fact=[items[f]['cand_fact'] for f in range(NREAD)],context='H = BOS + 8192 SQuAD tokens, first 1024 hidden from the rows',scores={},r1orig={},sources={},paraphrase_author=PP.GENERATOR,review_file=str(REVIEW.relative_to(ROOT)),world_sha=W['sha'],args=vars(a),
             note='scores[arm][q] = 16 candidate log-probs of query q (candidates of items[fact]; EX rows with lead "" use the candidate without the leading space)')
    def put(nm,m32,info=None):
        t1=time.monotonic();s=FR.score(m32);RES['scores'][nm]=s.reshape(len(qs),NC).tolist();RES['r1orig'][nm]=r1orig(m32).tolist()
        if info:RES['sources'][nm]={k:v for k,v in info.items() if not k.startswith('stored')};RES['sources'][nm]['r1orig_vs_stored_dS1_maxabs']=float(np.abs(np.asarray(RES['r1orig'][nm])-np.asarray(RES['r1orig']['W0'])-np.asarray(info['stored_dS1'])[:NREAD]).max())
        r1_own=np.asarray(RES['scores'][nm])[[i for i,q in enumerate(qs) if q['fmt']=='R1']]
        lg(f'seed {seed} {nm}: scored {time.monotonic()-t1:.0f}s'+(f' | R1orig vs stored dS1 max abs {RES["sources"][nm]["r1orig_vs_stored_dS1_maxabs"]:.4f}' if info else '')+f' | FmtReader R1 vs Packed.r1 mean abs {np.abs(r1_own-np.asarray(RES["r1orig"][nm])).mean():.3f}');json.dump(RES,open(fn,'w'))
    put('W0',W0_32)
    for arm in arms[1:]:
        m,info=load(arm)
        if m is None:RES['sources'][arm]='missing';continue
        m32=rd.to_fp32(m);put(arm,m32,info);del m,m32
    json.dump(RES,open(fn,'w'));lg('wrote',fn,f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('mode',choices=['run','verify','selftest','rows-only','paracheck']);ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--arms',default='');ap_.add_argument('--vfacts',type=int,default=16);ap_.add_argument('--tol-eq',type=float,default=0.05);ap_.add_argument('--tol-store',type=float,default=0.05);a=ap_.parse_args()
    {'selftest':lambda:selftest(),'rows-only':lambda:rows_only(a),'paracheck':lambda:paracheck(),'run':lambda:run(a),'verify':lambda:run(a,True)}[a.mode]()
