"""Stream answer-NLL decomposition over the 32 exposed places + the POWN write (job 1404 'viscand'; Hans 12/26 KST approval "1. E2E는 바로 8시드로 실행합니다. POWN을 포함해 기존 쓰기 조건 전체에서 스트림 NLL 분해를 진행해 주세요"; GPU; NEW file = a copy of e59_viscross.py (job 1399b, unchanged) with two additions; implementation thread 12/26; EXPLORATORY; no threshold).
Everything of e59_viscross.py (write W0 / NAT / P0s / P1s / ISO1, the online natural reader, reads ORIG / OWN / OTHER / ALL at k = 7, 15, ..., 127 with the weights right before the update, place NLL of the 16 read facts) plus:
  POWN  NEW write arm: the P-type mask e59_hidearms 'SAME' (the sentence rows of chunk k cannot see the earlier mentions of their OWN fact in the window; everything else natural; loss = whole chunk) -> the 2 x 2 NAT / POWN / P0s / P1s;
  CAND  at the read points --cand-points (default 7, 15, 31, 63, 95, 127) and the keeps ORIG and OWN: for every read fact of chunk k, the SEQUENCE log-probability of each of the 32 places of the world (all exposed in every chunk) written at the fact's place position (the same leading-space rule as the stream), with the same prefix (the chunk up to the place, the window, the reader's carried state) and the same weights: log p(cand) = sum over its tokens; tokens are fed by modifying the chunk at the place positions (causal: later tokens do not matter); prefixes shared by candidates are computed once (the gold path from the unmodified forward). Stored: the 32 log-probabilities per read fact, the gold index, the stream rank of the sentence. Decomposition (analysis): Answer = -log p(gold); Candidate-set = -log sum_C p; Within-set = Answer - Candidate-set; within-set top-1 / rank; uniform baselines ln 32 and ln(32 - rank).
  Checks: the gold candidate's sequence log-probability equals minus the place NLL of the keep read (same forward, max abs reported, smoke tolerance 1e-3); candidate strings distinct and prefix-free in tokens (CPU selftest).
  python3 e61_viscand.py --seed 231 --out O --arms NAT,P0s,P1s,POWN | --arms ISO1 | --arms NOTTT  [--nch 128] [--every 8] [--cand-points 7,15,31,63,95,127]
  python3 e61_viscand.py --selftest [--seeds 231,...]      CPU, no model: keeps, candidate tables (32 distinct, prefix-free, gold = stream tokens), request plan"""
import sys,os,json,time,math,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import e59_onlinenll as ON
CH=1024;NW=8;WIN=NW*CH;NREAD=16;KEEPS=('ORIG','OWN','OTHER','ALL');CKEEPS=('ORIG','OWN');NG=1024
def mask_objs(chunks,seed,lg=print):
    import e59_u12 as U,e59_hidearms as H
    return {'OWN':U.uv_for('SAME',chunks,lg),'OTHER':H.uv_for('OTHERONLY',chunks,seed,lg),'ALL':U.uv_for('SAME_U1U2',chunks,lg)}
def keeps_for(MO,k,keep_all):
    """bool keeps of chunk k: ORIG = keep_all (broadcast to [CH, WIN+CH]), the three hide masks"""
    base=np.broadcast_to(np.asarray(keep_all,bool),(CH,WIN+CH)).copy();out={'ORIG':base}
    for nm,u in MO.items():out[nm]=np.asarray(u.keep(k,None,None,None,None,keep_all)[0],bool)
    return out
def place_table(w,ids,tk,ap,k):
    """per read-fact place token of chunk k: NLL index, fact, token index, order, rank, n_first"""
    P=[f['P'] for f in w['facts']];rows=[]
    for d in ap[k]:
        if int(d['fact'])>=NREAD:continue
        lead=d['place'][0]!=d['span'][0];first=int(ids[k*CH+d['place'][0]]);nf=sum(tk.encode((' ' if lead else '')+p,add_special_tokens=False).ids[0]==first for p in P)
        r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0])
        for j,t in enumerate(d['place']):rows.append(dict(ix=int(t-1),fact=int(d['fact']),j=j,ntok=len(d['place']),order=d['order'],rank=int(r),n_first=int(nf)))
    return rows
def cand_table(w,ids,tk,ap,k):
    """per read fact of chunk k: place start p0, the 32 candidate token sequences (world places, leading-space rule of the position), gold index, rank"""
    P=[f['P'] for f in w['facts']];out=[]
    for d in ap[k]:
        if int(d['fact'])>=NREAD:continue
        lead=d['place'][0]!=d['span'][0];p0=int(d['place'][0]);cs=[tk.encode((' ' if lead else '')+x,add_special_tokens=False).ids for x in P];g=int(d['fact'])
        gold=[int(t) for t in ids[k*CH+p0:k*CH+p0+len(cs[g])]];assert cs[g]==gold and list(d['place'])==list(range(p0,p0+len(gold))),('gold candidate != stream place tokens',k,g)
        r=sum(1 for e in ap[k] if e['span'][0]<d['span'][0]);out.append(dict(fact=g,p0=p0,cands=cs,gold=g,rank=int(r),order=d['order'],fits=bool(p0+max(len(c) for c in cs)<=CH and p0>=1)))
    return out
def cand_plan(ct,chunk_ids):
    """requests: {prefix tuple -> [(pos, tok, fact_row, cand)]}; prefix () = the unmodified forward (also any prefix equal to the stream tokens = the gold path)"""
    plan={}
    for fi,e in enumerate(ct):
        if not e['fits']:continue
        p0=e['p0']
        for ci,cs in enumerate(e['cands']):
            for dd in range(len(cs)):
                u=tuple(cs[:dd]);real=tuple(int(x) for x in chunk_ids[p0:p0+dd]);key=('BASE',) if u==real else (fi,u)
                plan.setdefault(key,[]).append((p0-1+dd,int(cs[dd]),fi,ci))
    return plan
def selftest(seeds):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP
    U.install();tk=LP.tk_load();NFW=[]
    for seed in seeds:
        enc,w,tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0]);ch=w['chunks'];ap,miss,tot=LP.answer_positions(w,tk,128);assert miss==0
        MO=mask_objs(ch,seed,lambda *x:None);keep_all=np.ones(WIN+CH,bool)
        for k in (7,15,63,127):
            K=keeps_for(MO,k,keep_all);rows=np.zeros(CH,bool);sent={}
            for x in ch[k]['sents']:rows[int(x['start']):int(x['end'])]=True;sent[int(x['fact'])]=(int(x['start']),int(x['end']))
            for nm in ('OWN','OTHER','ALL'):assert (K[nm][~rows]==K['ORIG'][~rows]).all() and (K[nm][:,WIN:]==K['ORIG'][:,WIN:]).all(),('only sentence rows, only the window',nm)
            assert not (K['OWN']&~K['ORIG']).any() and not (K['ALL']&~K['OWN']).any() and not (K['ALL']&~K['OTHER']).any(),'ALL hides the union of OWN and OTHER'
            assert ((~K['ALL'])==((~K['OWN'])|(~K['OTHER']))).all(),'ALL = OWN or OTHER hidden'
            for f,(a,b) in sent.items():
                own=np.zeros(WIN,bool);oth=np.zeros(WIN,bool)
                for c in range(max(0,k-NW),k):
                    off=(c-k+NW)*CH
                    for x in ch[c]['sents']:(own if int(x['fact'])==f else oth)[off+int(x['start']):off+int(x['end'])]=True
                assert ((~K['OWN'][a,:WIN])==own).all() and ((~K['OTHER'][a,:WIN])==oth).all(),('hidden keys of a sentence row',seed,k,f)
            T=place_table(w,ids,tk,ap,k);assert len({r['fact'] for r in T})==NREAD and all(1<=r['n_first']<=32 and 0<=r['rank']<32 for r in T)
            ct=cand_table(w,ids,tk,ap,k);assert len(ct)==NREAD and all(len(e['cands'])==32 and len({tuple(c) for c in e['cands']})==32 for e in ct),'32 distinct candidates'
            for e in ct:
                for a_ in e['cands']:
                    for b_ in e['cands']:assert a_ is b_ or tuple(b_[:len(a_)])!=tuple(a_),('candidate token sequences must be prefix-free (mutually exclusive strings)',k,e['fact'])
            pl=cand_plan(ct,ids[k*CH:(k+1)*CH]);nf=len([x for x in pl if x!=('BASE',)]);NFW.append(nf);assert sum(len(v) for v in pl.values())==sum(len(c) for e in ct if e['fits'] for c in e['cands'])
        print(f'seed {seed}: keeps ORIG / OWN / OTHER / ALL exact at chunks 7 / 15 / 63 / 127; place tables ok; candidate tables: 32 distinct prefix-free place strings, gold = stream tokens; modified forwards per read point and keep {NFW[-4:]}',flush=True)
    print(f'e61_viscand selftest ok (modified forwards per read point and keep: mean {np.mean(NFW):.0f}, max {max(NFW)})',flush=True)
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);arms=[x for x in a.arms.split(',') if x];t_all=time.monotonic()
    w,ids0,sha,ap=ON.world(seed);NCH=a.nch;KS=[k for k in range(a.every-1,NCH,a.every)];import e59_leak_probe as LP;tk=LP.tk_load()
    TB={k:place_table(w,ids0,tk,ap,k) for k in KS};KC=[int(x) for x in a.cand_points.split(',') if int(x) in KS];CT={k:cand_table(w,ids0,tk,ap,k) for k in KC};PL={k:cand_plan(CT[k],ids0[k*CH:(k+1)*CH]) for k in KC};MO=mask_objs(w['chunks'],seed,lg);FACT={}
    for k in KS:
        f=np.zeros(CH,bool)
        for x in w['chunks'][k]['sents']:f[max(int(x['start'])-1,0):max(int(x['end'])-1,0)]=True
        FACT[k]=f
    SH={}
    def setup(L):
        """once per process: natural record of the stream (weight independent) and the jitted masked suffix forward"""
        if 'rec' in SH:return
        import s3
        t0=time.monotonic()
        with L.rt.mesh:Kh,Vh,_=L.record(ids0[:NCH*CH])      # 1399 smoke 12/24: the NOTTT path has no engine mesh context around it (with_sharding_constraint needs a mesh); inside run_stream the extra mesh context is a no-op
        SH['rec']={'real':(Kh,Vh)};lg(f'  viscross: natural K,V recorded {time.monotonic()-t0:.0f}s')
        S3SUF=s3.S3SUF
        @eqx.filter_jit
        def mfwd(m,st,c,pref_,kmask):
            S3SUF['kmask']=kmask
            try:o=m.language_model.suffix_call(prefix_outputs=pref_,state=st,seq=c)
            finally:S3SUF.clear()
            lgt=o.logits.astype(jnp.float32);return jax.scipy.special.logsumexp(lgt,axis=-1)-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0]
        SH['mfwd']=mfwd
        @eqx.filter_jit
        def cfwd(m,st,c,pref_,kmask,pos,tok):
            S3SUF['kmask']=kmask
            try:o=m.language_model.suffix_call(prefix_outputs=pref_,state=st,seq=c)
            finally:S3SUF.clear()
            lg_=o.logits.astype(jnp.float32)[pos];return jnp.take_along_axis(lg_,tok[:,None],axis=-1)[:,0]-jax.scipy.special.logsumexp(lg_,axis=-1)
        SH['cfwd']=cfwd
    class XReader(ON.Reader):
        def __init__(s,L,*aa):super().__init__(*aa);s.L=L;s.res={};s.cand={};s.csec=0.0;s.nfw=0;setup(L)
        def step(s,m):
            k=s.k
            if k in KS:
                rt=s.rt;L=s.L
                with rt.mesh:
                    Kc,Vc,keep_all,_st,_pl=L.window_inputs('NAT',k,1,SH['rec'],{'real':s.st},[])
                    K=keeps_for(MO,k,keep_all);c=rt.chunk(s.seq,k);ids_k=jnp.asarray(ids0[k*CH:(k+1)*CH],dtype=jnp.int32);valid=np.asarray(c.loss_masks,bool);r={}
                    for nm in KEEPS:
                        kp=jnp.asarray(K[nm]);pref=L.prefix_masked(m,ids_k,Kc,Vc,jnp.int32(k*CH),kp);nll=np.asarray(SH['mfwd'](m,s.st,c,pref,kp),np.float64)
                        r[nm]=dict(place=[float(nll[t['ix']]) for t in TB[k]],fact_mean=float(nll[FACT[k]&valid].mean()),bg_mean=float(nll[~FACT[k]&valid].mean()),n_hidden=int((~K[nm]).sum()))
                        if k in KC and nm in CKEEPS:
                            t0=time.monotonic();ct=CT[k];lp=[[0.0]*32 for _ in ct]
                            for key,reqs in PL[k].items():
                                if key==('BASE',):c_,pr_=c,pref
                                else:
                                    fi,u=key;p0=ct[fi]['p0'];ix=jnp.arange(p0,p0+len(u));ids_m=ids_k.at[ix].set(jnp.asarray(u,dtype=jnp.int32));c_=type(c)(input_ids=c.input_ids.at[ix].set(jnp.asarray(u,dtype=c.input_ids.dtype)),target_tokens=c.target_tokens,loss_masks=c.loss_masks);pr_=L.prefix_masked(m,ids_m,Kc,Vc,jnp.int32(k*CH),kp);s.nfw+=1
                                for g0 in range(0,len(reqs),NG):
                                    rq=reqs[g0:g0+NG];n_=len(rq);pos=np.zeros(NG,np.int32);tok=np.zeros(NG,np.int32);pos[:n_]=[x[0] for x in rq];tok[:n_]=[x[1] for x in rq]
                                    v=np.asarray(SH['cfwd'](m,s.st,c_,pr_,kp,jnp.asarray(pos),jnp.asarray(tok)),np.float64)[:n_]
                                    for (pp,tt,fi_,ci),x in zip(rq,v):lp[fi_][ci]+=float(x)
                            gold_lp=[lp[i][e['gold']] for i,e in enumerate(ct) if e['fits']];gold_nll={t['fact']:0.0 for t in TB[k]}
                            for t in TB[k]:gold_nll[t['fact']]+=r[nm]['place'][TB[k].index(t)]
                            chk=max(abs(lp[i][e['gold']]+gold_nll[e['fact']]) for i,e in enumerate(ct) if e['fits'])
                            s.cand.setdefault(k,{})[nm]=dict(logp=lp,check_gold_vs_place_nll=chk);s.csec+=time.monotonic()-t0
                s.res[k]=r
            super().step(m)
            if k in KS:s.res[k]['ORIG_unmasked_reader_place']=[float(s.nll[k][t['ix']]) for t in TB[k]]
    def save(arm,R,extra=None):
        extra=dict(extra or {},cand_points=KC,cand_tables={str(k):[dict(fact=e['fact'],p0=e['p0'],gold=e['gold'],rank=e['rank'],order=e['order'],fits=e['fits'],cand_len=[len(c) for c in e['cands']]) for e in CT[k]] for k in KC},cand={str(k):R.cand.get(k,{}) for k in KC},cand_sec=R.csec,cand_forwards=R.nfw,cand_check_max=max([R.cand[k][nm]['check_gold_vs_place_nll'] for k in R.cand for nm in R.cand[k]] or [float('nan')]))
        assert R.k==NCH and sorted(R.res)==KS,(arm,R.k,sorted(R.res))
        np.savez_compressed(out/f'onlinenll_{arm}_s{seed}.npz',nll=R.nll,valid=R.valid)
        chk=max(abs(a_-b_) for k in KS for a_,b_ in zip(R.res[k]['ORIG']['place'],R.res[k]['ORIG_unmasked_reader_place']))
        json.dump(dict(seed=seed,arm=arm,nch=NCH,stream_sha=sha,read_points=KS,keeps=list(KEEPS),tables={str(k):TB[k] for k in KS},reads={str(k):R.res[k] for k in KS},check_orig_vs_unmasked_reader_place_max_abs=chk,**(extra or {})),open(out/f'viscand_{arm}_s{seed}.json','w'))
        lg(f'seed {seed} {arm}: viscand saved; candidate scoring {extra["cand_forwards"]} modified forwards {extra["cand_sec"]:.0f}s, gold check max {extra["cand_check_max"]:.2e}; ORIG (masked path) vs unmasked reader, place tokens max abs {chk:.4f}; '+' | '.join(f'{nm} place mean {np.mean([np.mean(R.res[k][nm]["place"]) for k in KS]):.3f}' for nm in KEEPS))
    import e55_iso as ISO
    if arms==['NOTTT']:
        import e55_run as R55,e57_natmask_run as NM,e57_qband_run as QR
        NM.register_engine();QR.K0=0;NM.K0=0;LD,_s3,_C=R55.lab();rt=LD.Runtime();L=ISO.Iso55(rt,save_dir=out/'states_unused',canary=None);R=XReader(L,rt,ids0,NCH,lg)
        for k in range(NCH):R.step(rt.base)
        save('NOTTT',R);lg('done',f'{time.monotonic()-t_all:.0f}s');return
    orig=ISO.Iso55.set_inner;RD=[]
    def set_inner(self,m,newp):
        onl=getattr(self,'_onl',None)
        if onl is None:
            arm=pathlib.Path(str(self.save_dir)).name.split('_',1)[1];onl=(arm,XReader(self,self.rt,ids0,NCH,lg));self._onl=onl;RD.append(onl);lg(f'  viscross reader for {arm} ready')
        onl[1].step(m);return orig(self,m,newp)
    ISO.Iso55.set_inner=set_inner
    if arms==['ISO1']:
        import e59_cbo as CB
        CB.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=False,selftest=False,check=False,arms='ISO1',base_dir='experiments/exp07_write_ladder/kvmulti'))
        r=json.load(open(out/f'cbo_s{seed}.json'));assert all(e['n_packed']==1 for e in r['arms']['ISO1']['steps']),'ISO1: one packed step per chunk is required for the reader hook'
    else:
        assert set(arms)<={'NAT','P0s','P1s','POWN'},arms
        import e59_kvmulti as KV,e59_kvpos2 as KP
        KP.CONDS['NAT']=('nat','NAT');KP.CONDS['POWN']=('ha','SAME');KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0','POWN':'POWN'}[x] for x in arms}
        KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=False,selftest=False))
    ISO.Iso55.set_inner=orig
    assert sorted(x[0] for x in RD)==sorted(arms),('one reader per arm expected',[x[0] for x in RD],arms)
    kv=json.load(open(out/f'kvmulti_s{seed}.json')) if arms!=['ISO1'] else None
    for arm,R in RD:
        ex={}
        if kv is not None and arm in ('P0s','P1s','POWN'):      # check (2): the in-run diag of this rerun (same chunks) vs the reader's OTHER / ALL
            dg=kv['arms'][arm]['diag'];own,oth={'P0s':('OTHER','ALL'),'P1s':('ALL','OTHER'),'POWN':('OWN','ALL')}[arm];d=[]
            for k in KS:
                e=dg.get(str(k+1))
                if e is None:continue
                ix=[t['ix'] for t in TB[k]];assert sorted(ix)==list(e['idx']),('place positions differ from the diag',arm,k)
                mp={t['ix']:i for i,t in enumerate(TB[k])}
                for i,a_,b_ in zip(e['idx'],e['nll_own'],e['nll_other']):d+=[abs(R.res[k][own]['place'][mp[i]]-a_),abs(R.res[k][oth]['place'][mp[i]]-b_)]
            ex['check_vs_inrun_diag_max_abs']=float(max(d)) if d else None;ex['check_vs_inrun_diag_mean_abs']=float(np.mean(d)) if d else None
            lg(f'  check {arm}: reader OTHER / ALL vs the in-run kvmulti diag (write-chain suffix state, same weights) max abs {ex["check_vs_inrun_diag_max_abs"]}, mean {ex["check_vs_inrun_diag_mean_abs"]}')
        save(arm,R,ex)
    lg('done',f'{time.monotonic()-t_all:.0f}s')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT,P0s,P1s');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8);ap_.add_argument('--cand-points',default='7,15,31,63,95,127')
    ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--seeds',default='231,232,233,234,235,236,237,238');a=ap_.parse_args()
    selftest([int(x) for x in a.seeds.split(',')]) if a.selftest else run(a)
