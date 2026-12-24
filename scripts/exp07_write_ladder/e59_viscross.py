"""Visibility cross experiment: write condition x read visibility (job 1399 'viscross'; Hans 12/24 KST approval "쓰기 4조건 × 읽기 4조건 가시성 교차 실험 (E2E×BindBench, NAT·ISO·W0 포함, 8청크마다, 8시드)"; GPU; NEW file, e59_onlinenll.py / e59_kvmulti.py / e59_cbo.py and every mask file UNCHANGED; implementation thread 12/24; EXPLORATORY: conditions, read points and metrics fixed before the results, every run reported; no threshold).
WRITE conditions (the stored write code, as job 1384 calls it): W0 (= NOTTT, no update), NAT, P0s (SAMEVIS = OTHERONLY write mask), P1s (C0 = SAME_U1U2), ISO1 (e59_cbo, one isolated packed step per chunk). TTT-E2E 3B x U12 (BindBench), 128 chunks, seeds 231-238.
READ (new; the same reader for every write condition): at every 8th chunk k = 7, 15, ..., 127, with the weights right BEFORE the update of chunk k, the chunk is scored on the ORIGINAL stream under four visibility keeps of the sentence rows of chunk k (the masks of the write runs; same mask in all 32 layers: prefix_masked + suffix kmask):
  ORIG   nothing hidden (the natural keep of the window);
  OWN    only the fact's OWN earlier mentions hidden (e59_u12 'SAME');
  OTHER  only the OTHER facts' earlier sentences hidden (e59_hidearms 'OTHERONLY' = the P0s mask);
  ALL    every earlier fact sentence hidden (e59_u12 'SAME_U1U2' = C0 = the P1s mask).
  Window K,V = the natural record of the stream (frozen prefix layers, weight independent); carried suffix state = the reader's own online natural cache of job 1384 (advanced at the end of every chunk with the weights at the start of that chunk, never by a masked pass) - identical rule for every write condition; ISO1 is read on the whole original stream too.
Stored per condition, seed, read point, keep: NLL of every place token of the 16 read facts (fact, token index, order name_first / place_first, rank r of the sentence in the chunk, number of the 32 places sharing the first token as written = frequency baselines), mean NLL of the fact-sentence tokens and of the background; plus the job 1384 unmasked online NLL (all chunks) for the reproduction check.
Checks: (1) ORIG through prefix_masked vs the 1384 unmasked full-stream-prefix reader on the same chunk (bf16-level, max abs reported); (2) P0s / P1s OTHER and ALL vs the stored job 1348 kvmulti diag (nll_own / nll_other, same chunks, same rule) - reported; (3) chunk 7 of W0: keeps differ from each other; (4) the write runs reproduce 1384 (e59_onlinenll --compare against the stored onlinenll directory).
  python3 e59_viscross.py --seed 231 --out O --arms NAT,P0s,P1s | --arms ISO1 | --arms NOTTT  [--nch 128] [--every 8]
  python3 e59_viscross.py --selftest [--seeds 231,...]      CPU, no model: keeps (OWN / OTHER / ALL / ORIG) on the real chunks, place tables"""
import sys,os,json,time,math,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import e59_onlinenll as ON
CH=1024;NW=8;WIN=NW*CH;NREAD=16;KEEPS=('ORIG','OWN','OTHER','ALL')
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
def selftest(seeds):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP
    U.install();tk=LP.tk_load()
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
        print(f'seed {seed}: keeps ORIG / OWN / OTHER / ALL exact at chunks 7 / 15 / 63 / 127 (only sentence rows, only window keys; OWN = own earlier mentions, OTHER = other facts, ALL = union); place tables ok',flush=True)
    print('e59_viscross selftest ok',flush=True)
def run(a):
    import jax,jax.numpy as jnp,equinox as eqx
    lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);arms=[x for x in a.arms.split(',') if x];t_all=time.monotonic()
    w,ids0,sha,ap=ON.world(seed);NCH=a.nch;KS=[k for k in range(a.every-1,NCH,a.every)];import e59_leak_probe as LP;tk=LP.tk_load()
    TB={k:place_table(w,ids0,tk,ap,k) for k in KS};MO=mask_objs(w['chunks'],seed,lg);FACT={}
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
    class XReader(ON.Reader):
        def __init__(s,L,*aa):super().__init__(*aa);s.L=L;s.res={};setup(L)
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
                s.res[k]=r
            super().step(m)
            if k in KS:s.res[k]['ORIG_unmasked_reader_place']=[float(s.nll[k][t['ix']]) for t in TB[k]]
    def save(arm,R,extra=None):
        assert R.k==NCH and sorted(R.res)==KS,(arm,R.k,sorted(R.res))
        np.savez_compressed(out/f'onlinenll_{arm}_s{seed}.npz',nll=R.nll,valid=R.valid)
        chk=max(abs(a_-b_) for k in KS for a_,b_ in zip(R.res[k]['ORIG']['place'],R.res[k]['ORIG_unmasked_reader_place']))
        json.dump(dict(seed=seed,arm=arm,nch=NCH,stream_sha=sha,read_points=KS,keeps=list(KEEPS),tables={str(k):TB[k] for k in KS},reads={str(k):R.res[k] for k in KS},check_orig_vs_unmasked_reader_place_max_abs=chk,**(extra or {})),open(out/f'viscross_{arm}_s{seed}.json','w'))
        lg(f'seed {seed} {arm}: viscross saved; ORIG (masked path) vs unmasked reader, place tokens max abs {chk:.4f}; '+' | '.join(f'{nm} place mean {np.mean([np.mean(R.res[k][nm]["place"]) for k in KS]):.3f}' for nm in KEEPS))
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
        assert set(arms)<={'NAT','P0s','P1s'},arms
        import e59_kvmulti as KV,e59_kvpos2 as KP
        KP.CONDS['NAT']=('nat','NAT');KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0'}[x] for x in arms}
        KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=False,selftest=False))
    ISO.Iso55.set_inner=orig
    assert sorted(x[0] for x in RD)==sorted(arms),('one reader per arm expected',[x[0] for x in RD],arms)
    kv=json.load(open(out/f'kvmulti_s{seed}.json')) if arms!=['ISO1'] else None
    for arm,R in RD:
        ex={}
        if kv is not None and arm in ('P0s','P1s'):      # check (2): the in-run diag of this rerun (same chunks) vs the reader's OTHER / ALL
            dg=kv['arms'][arm]['diag'];own,oth=('OTHER','ALL') if arm=='P0s' else ('ALL','OTHER');d=[]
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
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT,P0s,P1s');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8)
    ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--seeds',default='231,232,233,234,235,236,237,238');a=ap_.parse_args()
    selftest([int(x) for x in a.seeds.split(',')]) if a.selftest else run(a)
