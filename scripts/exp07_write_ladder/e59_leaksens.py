"""Indirect-leak sensitivity of the write masks (P1 #13, job 1394 'leaksens', E59 [S1216-MASKCTRL] part B; Hans 12/17 11:36 KST "남은 P1 중 13번 간접 누출 점검만 우선 진행"; GPU, FORWARD ONLY, no write, no update; NEW file, every existing file UNCHANGED; implementation thread 12/17; descriptive, no threshold).
Question: under the P1s mask (C0 = SAME_U1U2: the sentence rows of chunk k see no fact sentence of the earlier chunks in the 8-chunk window, own earlier mentions included), does the information of the hidden earlier sentences still reach the prediction of the answer (the place tokens of the fact sentences of chunk k) through tokens that ARE visible: the natural window K,V of the background tokens (recorded on the natural stream), the carried suffix state, the hidden states of the current chunk?
Counterfactual: the stream with the place of every fact replaced by its X4 fake place (e59_forminfo.tables: same generator class, same token length, no token shared with a real place / name, never in the stream) in the 8 window chunks k-8..k-1 ONLY (chunk k and everything before k-8 are real; positions and lengths unchanged; rare entities without a leading space: e59_forminfo._fit). Seed 237 has 29 X4 places for 32 facts: the X4 order of e59_forminfo.tables is kept for the first 29 facts and the last 3 facts get places of the same class that share no FIRST token with a real place / name or with another fake place (the second token may be shared), are not in the stream bigrams, are not used / fresh places (if there are not enough such first tokens, the first token may be one of another fake place); seeded random.Random('E59leaksens|X4ext|237') (flagged per fact in the output).
Run (e55_core.run_stream, the job 1348 write path of e59_kvmulti.py with the update removed: write_step returns the weights unchanged): weights W = W0 (base), P0s e128, P1s e128 (the stored job 1348 finals, experiments/exp07_write_ladder/kvmulti/states, hash checked against the stored json). Per seed and W: the REAL stream 0..112 (natural K,V recorded once, carried suffix state built with W); at every measured chunk k in {16, 48, 80, 112} the chunk is scored under three masks with the window inputs of that chunk: NAT (everything visible), P0s (SAMEVIS = OTHERONLY), P1s (C0). The COUNTERFACTUAL stream of chunk k is run from chunk k-8 (start_chunk, carried suffix state of the real run at the start of chunk k-8 = identical inputs before the window) to chunk k and scored the same way.
Per fact sentence of chunk k (all 32 facts): NLL of the place tokens (sum, teacher forced), first-place-token logit margin gold - fake place of the fact; background NLL (mean over non-fact target positions) as a scale. Sensitivity = cf - real (NLL) / real - cf (margin): > 0 = the earlier mentions (as written in the real stream) help the answer. Noise floor (smoke): the real stream run from chunk k-8 the same way (= the cf code path with the real tokens) vs the full real run.
  python3 e59_leaksens.py --seed 231 --out O [--chunks 16,48,80,112] [--weights W0,P0s,P1s] [--states D] [--ref D] [--noise]
  python3 e59_leaksens.py --selftest [--seeds 231,...]      CPU, no model: counterfactual streams and index tables"""
import sys,os,json,time,random,pathlib,argparse,hashlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;NREAD=16
def fake_places(w,ids,tk,enc):
    """fact id -> fake place (X4 of e59_forminfo.tables; seed 237: extended, see the header), and the set of facts with an extended place"""
    import e59_forminfo as FI,gen_facts as G
    T=FI.tables(w,ids,tk,enc);F=w['facts']
    if T['fake_place'] is not None:return dict(T['fake_place']),[]
    t=lambda s:tk.encode(s,add_special_tokens=False).ids;seed=w['seed'];L=w['place_len']
    ent=set(x for f in F for x in t(' '+f['P'])+t(' '+f['X'])+t(f['P'])+t(f['X']));bigr={(a,b) for a,b in zip(np.asarray(ids).tolist(),np.asarray(ids)[1:].tolist())}
    used={f['P'] for f in F}|{f['P'] for f in w.get('names',{}).get('facts',[])}|{f['P'] for f in w.get('decoy',{}).get('facts',[])}|set(w.get('unexposed',[]))|set(G.fresh_places(w,enc,4))
    allc=sorted({x+y for x in G.PL_PREX for y in G.PL_SUFX}-used)
    cls=[c for c in allc if len(t(' '+c))==L and not set(t(' '+c)+t(c))&ent and tuple(t(' '+c)) not in bigr]
    r=random.Random(f'E59forminfo|X4|{seed}');r.shuffle(cls);byfirst={}
    for c in cls:byfirst.setdefault(t(' '+c)[0],[]).append(c)
    fake=[]
    while len(fake)<len(cls):
        for k_ in sorted(byfirst):
            if byfirst[k_]:fake.append(byfirst[k_].pop())
    firsts={t(' '+c)[0] for c in fake}|{t(c)[0] for c in fake}
    ext=[c for c in allc if c not in fake and len(t(' '+c))==L and not {t(' '+c)[0],t(c)[0]}&(ent|firsts) and tuple(t(' '+c)) not in bigr];r2=random.Random(f'E59leaksens|X4ext|{seed}');r2.shuffle(ext)
    pick=[];fs=set()
    for c in ext:
        if t(' '+c)[0] not in fs:pick.append(c);fs.add(t(' '+c)[0])
        if len(fake)+len(pick)==len(F):break
    if len(fake)+len(pick)<len(F):      # not enough new first tokens: then places whose first token is already used by ANOTHER fake place (still no token shared with a real place / name in the first position)
        for c in ext+[c for c in allc if c not in fake and c not in ext and len(t(' '+c))==L and not {t(' '+c)[0],t(c)[0]}&ent and tuple(t(' '+c)) not in bigr]:
            if len(fake)+len(pick)==len(F):break
            if c not in pick:pick.append(c)
    fake=fake+pick;assert len(fake)==len(F),('too few fake places even with the extension',len(fake))
    return {int(f['id']):fake[i] for i,f in enumerate(F)},[int(f['id']) for f in F[len(F)-len(pick):]]
def cf_stream(w,ids,tk,ap,fp,k):
    """the counterfactual stream of measured chunk k: places replaced in chunks k-8..k-1 only"""
    import e59_forminfo as FI
    t=lambda s:tk.encode(s,add_special_tokens=False).ids;out=np.array(ids,dtype=np.int64,copy=True)
    for c in range(max(0,k-NW),k):
        for d in ap[c]:
            pos=d['place'];lead=pos[0]!=d['span'][0];v=FI._fit(t,fp[int(d['fact'])],len(pos),lead)
            for p_,v_ in zip(pos,v):out[c*CH+p_]=v_
    return out
def fake_first(tk,ap_k,fp):
    """first token of the fake place as it would be written at the place position of the fact's sentence in chunk k (same leading-space rule)"""
    import e59_forminfo as FI
    t=lambda s:tk.encode(s,add_special_tokens=False).ids;return {int(d['fact']):int(FI._fit(t,fp[int(d['fact'])],len(d['place']),d['place'][0]!=d['span'][0])[0]) for d in ap_k}
def tables_k(ids,ap_k,k,ff):
    """NLL index of the place tokens (index = position - 1), first index, gold / fake first token, order, per fact (sorted by fact)"""
    rows=[]
    for d in sorted(ap_k,key=lambda d:int(d['fact'])):
        f=int(d['fact']);ix=[p_-1 for p_ in d['place']];assert ix[0]>=0
        rows.append(dict(fact=f,ix=ix,first=ix[0],gold=int(ids[k*CH+d['place'][0]]),fake=ff[f],order=d['order']))
    return rows
def selftest(seeds):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP,gen_facts as G
    U.install();tk=LP.tk_load();t=lambda s:tk.encode(s,add_special_tokens=False).ids
    for seed in seeds:
        enc,w,tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0],np.int64);nch=len(ids)//CH;ap,miss,tot=LP.answer_positions(w,tk,nch);assert miss==0
        fp,ext=fake_places(w,ids,tk,enc);F=w['facts'];ent=set(x for f in F for x in t(' '+f['P'])+t(' '+f['X'])+t(f['P'])+t(f['X']));real1={t(' '+f['P'])[0] for f in F}|{t(f['P'])[0] for f in F}
        assert len(set(fp.values()))==32 and not {t(' '+v)[0] for v in fp.values()}&real1 and not set(fp.values())&set(G.fresh_places(w,enc,4))
        assert all(not set(t(' '+fp[f])+t(fp[f]))&ent for f in fp if f not in ext),'X4 places share no token with a real place / name'
        ins=np.zeros(len(ids),bool);isp=np.zeros(len(ids),bool)
        for c in range(nch):
            for d in ap[c]:
                a,b=d['span'];ins[c*CH+a:c*CH+b]=True
                for p_ in d['place']:isp[c*CH+p_]=True
        nrare=0
        for k in (16,48,80,112):
            cf=cf_stream(w,ids,tk,ap,fp,k);ch=cf!=ids;win=np.zeros(len(ids),bool);win[(k-NW)*CH:k*CH]=True
            assert cf.shape==ids.shape and not ch[~(win&isp)].any() and ch[win&isp].mean()>0.99,'only the window place tokens change'
            assert not set(cf[win&isp].tolist())&{x for f in F for x in t(' '+f['P'])[:1]},'no real first place token left in the window places'
            ff=fake_first(tk,ap[k],fp);rows=tables_k(ids,ap[k],k,ff);assert len(rows)==32 and sorted(r['fact'] for r in rows)==list(range(32))
            for r in rows:
                d=[d for d in ap[k] if int(d['fact'])==r['fact']][0];assert ids[k*CH+r['first']+1]==r['gold'] and r['gold']!=r['fake'] and r['gold'] in {t(' '+F[r['fact']]['P'])[0],t(F[r['fact']]['P'])[0]}
                c_=[d_ for d_ in ap[k-1] if int(d_['fact'])==r['fact']][0];lead=c_['place'][0]!=c_['span'][0];lead_k=d['place'][0]!=d['span'][0]
                if lead==lead_k:assert cf[(k-1)*CH+c_['place'][0]]==r['fake'],'the fake first token = the token written in the window (same leading-space rule)'
                else:nrare+=1
        print(f'seed {seed}: 32 fake places ({len({t(" "+v)[0] for v in fp.values()})} distinct first tokens; {len(ext)} extended: facts {ext}), window place tokens replaced at 16 / 48 / 80 / 112, real elsewhere; place-token index tables of the measured chunks ok; lead mismatch cases {nrare}',flush=True)
    print('e59_leaksens selftest ok',flush=True)
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    import e55_run as R55,e55_iso as ISO,e57_natmask_run as NM,e57_qband_run as QR,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP,e59_shadow as SH
    from e59_kvpos2 import CONDS
    from e59_kvmulti import UVRec
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);t_all=time.monotonic()
    U.install();cell=U.CELL;ci=OR.register_cell(cell);ro=list(ci['read_apps']);LD,s3,C=R55.lab();rt=LD.Runtime()
    enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ro),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A'];ids0=np.asarray(ids0);nch=w['n_chunks'];tk=LP.tk_load();ap,miss,tot=LP.answer_positions(w,tk,nch);assert miss==0
    KS=[int(x) for x in a.chunks.split(',')];assert all(NW<=k<nch for k in KS);fp,ext=fake_places(w,ids0,tk,enc);CF={k:cf_stream(w,ids0,tk,ap,fp,k) for k in KS};TB={k:tables_k(ids0,ap[k],k,fake_first(tk,ap[k],fp)) for k in KS}
    REFJ=json.load(open(pathlib.Path(a.ref)/f'kvmulti_s{seed}.json'));assert sha==G.stream_sha(G.realize(w))
    def meas_fn(m,st_suf,c,pref_,kmask,fi,gt,ft):
        s3.S3SUF['kmask']=kmask
        try:o=m.language_model.suffix_call(prefix_outputs=pref_,state=st_suf,seq=c)
        finally:s3.S3SUF.clear()
        lgt=o.logits.astype(jnp.float32);lse=jax.scipy.special.logsumexp(lgt,axis=-1);nll=lse-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0];return nll,lgt[fi,gt]-lgt[fi,ft]
    meas_j=eqx.filter_jit(meas_fn)
    def score(k,m,st_suf,c,prefs_keeps,valid):
        rows=TB[k];fi=jnp.asarray([r['first'] for r in rows]);gt=jnp.asarray([r['gold'] for r in rows]);ft=jnp.asarray([r['fake'] for r in rows]);fact=np.zeros(CH,bool)
        for x in w['chunks'][k]['sents']:fact[max(int(x['start'])-1,0):max(int(x['end'])-1,0)]=True
        bg=valid&~fact[:len(valid)];res={}
        for nm,(pref_,keep_) in prefs_keeps.items():
            nll,mg=meas_j(m,st_suf,c,pref_,keep_,fi,gt,ft);nll=np.asarray(nll,np.float64);mg=np.asarray(mg,np.float64)
            res[nm]=dict(place_nll=[float(nll[r['ix']].sum()) for r in rows],margin=mg.tolist(),bg_nll=float(nll[bg].mean()),fact_nll=float(nll[fact[:len(valid)]&valid].mean()),n_hidden=int((~np.asarray(keep_)).sum()))
        return res
    RES=dict(seed=seed,chunks=KS,stream_sha=sha,fake_place=fp,extended_facts=ext,tables={str(k):TB[k] for k in KS},weights={},args=vars(a));RC={}
    NOISE=a.noise
    for wn in a.weights.split(','):
        L=ISO.Iso55(rt,save_dir=out/'states_unused',canary=None);L.rec_cache=RC
        if wn=='W0':m0=rt.base;hsh=None
        else:
            ref=REFJ['arms'][wn]['reads']['128']['final_state'];fn=pathlib.Path(a.states)/f's{seed}_{wn}'/f'final_{wn}_s{seed}.npz';m0=L.load_state(fn);hsh=s3.reuse._hash_pytree(m0.inner_parameters())[0];assert hsh==ref['_hash'],('stored final weights differ from the 1348 json',wn,seed,hsh,ref['_hash'])
        uv=UVRec(SH.mk_uv(CONDS['C0'],w,seed,lg));uv0=SH.mk_uv(CONDS['SAMEVIS'],w,seed,lg);rec={'real':{},'cf':{},'noise':{}};ST0={};cur={'tag':None}
        def ws(m,st_all,st_suf,c,pref,kmask,L=L,uv=uv,uv0=uv0,rec=rec,cur=cur):
            k=uv.stash[0]
            if cur['tag']=='real' and (k+NW) in KS:ST0[k+NW]=st_suf
            if k in KS and cur['tag'] is not None and (cur['tag']=='real' or k==cur['k']):
                kk,Kc,Vc,keep_all=uv.stash;ids_k=jnp.asarray(ids0[k*CH:(k+1)*CH],dtype=jnp.int32);valid=np.asarray(c.loss_masks,bool)
                keep0,_=uv0.keep(k,m,Kc,Vc,ids_k,keep_all);pk=jnp.int32(k*CH)
                PK={'P1s':(pref,kmask),'P0s':(L.prefix_masked(m,ids_k,Kc,Vc,pk,jnp.asarray(keep0)),jnp.asarray(keep0)),'NAT':(L.prefix_masked(m,ids_k,Kc,Vc,pk,jnp.asarray(keep_all)),jnp.asarray(keep_all))}
                rec[cur['tag']][str(k)]=score(k,m,st_suf,c,PK,valid)
            return eqx.partition(m,L.f)[0],jnp.asarray(0.0,jnp.float32),jnp.asarray(1.0,jnp.float32),jnp.asarray(0.0,jnp.float32)
        L.write_step=ws;t0=time.monotonic();cur['tag']='real'
        r=L.run_stream(NM.ENGINE,1,ids0,read_chunks=[],canary_chunks=[],nch=max(KS)+1,tag=f'leak_real_{wn}',log=lg,weights0=m0,chunks_meta=w['chunks'],uv=uv);assert r['final_hash']==s3.reuse._hash_pytree(m0.inner_parameters())[0],'the weights must not change';del r
        lg(f'seed {seed} {wn}: real stream to chunk {max(KS)} scored at {KS} ({time.monotonic()-t0:.0f}s)')
        for k in KS:
            for tag,stream in (('cf',CF[k]),)+((('noise',ids0),) if NOISE else ()):
                cur.update(tag=tag,k=k);t1=time.monotonic()
                r=L.run_stream(NM.ENGINE,1,stream,read_chunks=[],canary_chunks=[],nch=k+1,tag=f'leak_{tag}_{wn}_{k}',log=lg,weights0=m0,chunks_meta=w['chunks'],uv=uv,start_chunk=k-NW,sts0=ST0[k]);del r
                lg(f'seed {seed} {wn}: {tag} stream of chunk {k} (from chunk {k-NW}) scored ({time.monotonic()-t1:.0f}s)')
        RES['weights'][wn]=dict(state_hash=hsh,**rec);L.rec_cache=None;del L
        for k in KS:
            x=RES['weights'][wn];s=' | '.join(f"{nm} dNLL {np.mean(np.asarray(x['cf'][str(k)][nm]['place_nll'])-np.asarray(x['real'][str(k)][nm]['place_nll'])):+.3f} dMargin {np.mean(np.asarray(x['real'][str(k)][nm]['margin'])-np.asarray(x['cf'][str(k)][nm]['margin'])):+.3f}" for nm in ('NAT','P0s','P1s'))
            if NOISE:s+=' || noise P1s max |dNLL| '+f"{np.abs(np.asarray(x['noise'][str(k)]['P1s']['place_nll'])-np.asarray(x['real'][str(k)]['P1s']['place_nll'])).max():.2e}"
            lg(f'  {wn} chunk {k}: {s}')
    json.dump(RES,open(out/f'leaksens_s{seed}.json','w'),default=float);lg('wrote',out/f'leaksens_s{seed}.json',f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--chunks',default='16,48,80,112');ap_.add_argument('--weights',default='W0,P0s,P1s')
    ap_.add_argument('--states',default='experiments/exp07_write_ladder/kvmulti/states');ap_.add_argument('--ref',default='experiments/exp07_write_ladder/kvmulti');ap_.add_argument('--noise',action='store_true');ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--seeds',default='231,232,233,234,235,236,237,238');a=ap_.parse_args()
    selftest([int(x) for x in a.seeds.split(',')]) if a.selftest else run(a)
