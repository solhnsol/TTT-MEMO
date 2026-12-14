"""Run 1 'early exposure + online NLL' (job 1384 'onlinenll' = E59 [S1214-P0RUN1-OK]; Hans 12/14 KST; GPU; NEW file, no existing file is changed; implementation thread 12/14; EXPLORATORY: seeds, conditions and metrics fixed before the results, every run reported).
World / stream / write code = the stored runs, UNCHANGED and called from here: U12 (seeds 231-234), TTT-E2E 3B, 128 chunks, one clipped SGD step per chunk. NAT / P0s / P1s = e59_kvmulti.run (NAT as e59_nat.py = job 1371, P0s = SAMEVIS, P1s = C0 = job 1348), ISO1 = e59_cbo.run --arms ISO1 (jobs 1363 / 1366), NOTTT = W0 for every chunk (reader only).
MEMORY reads (familiarity / binding / top-1 / rank are computed by the analysis from them): the R1 read of those scripts (BOS + SQuAD 8192, 16 x 16 candidates = 12 exposed + 4 never exposed, raw scores) right AFTER the update of exposures 1, 2, 4, 8, 16, 32, 64, 96, 128; exposure 0 = the stored W0 R1 (W0_R1). NOTTT has no memory read (dS = 0 by definition).
ONLINE NLL (new): a separate UNMASKED reader. For every chunk k, with the weights of the condition right BEFORE the update of chunk k, the next-token NLL of every token of chunk k is computed on the ORIGINAL stream with plain SWA: prefix outputs = the natural full-stream prefix of the frozen prefix layers (rt.prefix(W0, stream), as the engine's natural chain), suffix state = the reader's own online cache: advanced at the end of every chunk with the weights at the start of that chunk and carried (never recomputed with later weights) - the engine rule of the natural chain (Iso55.read_state), identical for all conditions, separate from the masked write. ISO1 is read on the whole original stream too. The reader never changes weights or the write state.
  hook: Iso55.set_inner(m, newp) is called once per chunk by both write paths (e55_core.run_stream; e59_cbo ISO mode, one packed step per chunk on U12) with m = the weights before the update; the reader step for chunk k runs there, before the new weights are returned.
Stored per condition and seed: nll [128, 1024] float32 (NLL index i = target token k*1024 + i + 1, valid mask), per-chunk sums / counts for the token classes all / fact sentence (32 facts) / read-fact sentence (16) / answer = place tokens (all facts) / read-fact answer / background (no fact sentence); token-weighted means; the write script's own json (R1 reads, steps).
Built-in checks: NAT reader NLL of chunk k vs the NAT write CE of chunk k (same weights, natural; the write uses the recorded-window prefix, the reader the full-stream prefix -> bf16-level difference, max abs stored, --nat-tol); chunk 0: every condition's reader NLL equals NOTTT's (W0, nothing written yet); reader calls == chunks. Reproduction of the stored e128 runs (R1 dS at the shared exposures) is reported by --compare.
  python3 e59_onlinenll.py --seed 231 --out O --arms NAT,P0s,P1s [--nch 128]      (one kvmulti process, three arms)
  python3 e59_onlinenll.py --seed 231 --out O --arms ISO1
  python3 e59_onlinenll.py --seed 231 --out O --arms NOTTT
  python3 e59_onlinenll.py --compare --out O --seeds 231,232,233,234 [--nat-ref experiments/exp07_write_ladder/nat_pod] [--p-ref experiments/exp07_write_ladder/kvmulti] [--iso-ref experiments/exp07_write_ladder/redo1/iso1]
  python3 e59_onlinenll.py --selftest      (numpy: token classes on a toy chunk)"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NREAD=16;EXPO='1,2,4,8,16,32,64,96,128'
CLASSES=('all','fact','fact_read','ans','ans_read','bg')
def class_masks(chunks,ap,nch):
    """bool [nch, CH] per class over NLL indices: index i of chunk k predicts global token k*CH + i + 1"""
    T=nch*CH;fact=np.zeros(T+1,bool);fread=np.zeros(T+1,bool);ans=np.zeros(T+1,bool);aread=np.zeros(T+1,bool)
    for k in range(nch):
        for x in chunks[k]['sents']:
            a,b=k*CH+int(x['start']),k*CH+int(x['end']);fact[a:b]=True
            if int(x['fact'])<NREAD:fread[a:b]=True
        for d in ap[k]:
            for p_ in d['place']:
                ans[k*CH+p_]=True
                if int(d['fact'])<NREAD:aread[k*CH+p_]=True
    tgt=lambda z:z[1:T+1].reshape(nch,CH)
    M={'fact':tgt(fact),'fact_read':tgt(fread),'ans':tgt(ans),'ans_read':tgt(aread)};M['bg']=~M['fact'];M['all']=np.ones((nch,CH),bool)
    return M
def summarize(nll,valid,M):
    out={}
    for c in CLASSES:
        m=M[c]&valid;s=np.where(m,nll,0.0).sum(1);n=m.sum(1);out[c]=dict(sum=s.tolist(),n=n.astype(int).tolist(),mean=float(s.sum()/max(n.sum(),1)))
    return out
SHARED={}      # per process: the stream seq, the natural full-stream prefix output (weight independent: frozen prefix layers at W0) and ONE jitted forward, shared by every reader of the process
def shared(rt,ids0,nch):
    key=(id(rt),nch)
    if SHARED.get('key')!=key:
        import jax,jax.numpy as jnp,equinox as eqx,s3
        SHARED.clear();mask=np.zeros(nch*CH,bool);mask[:nch*CH-1]=True;seq=rt.seq(np.asarray(ids0)[:nch*CH],mask=mask)
        with rt.mesh:pref=rt.prefix(rt.base,seq)
        S3SUF=s3.S3SUF
        @eqx.filter_jit
        def fwd(m,st,c,pref_):
            S3SUF.clear();o=m.language_model.suffix_call(prefix_outputs=pref_,state=st,seq=c);lgt=o.logits.astype(jnp.float32)
            return jax.scipy.special.logsumexp(lgt,axis=-1)-jnp.take_along_axis(lgt,c.target_tokens[:,None],axis=-1)[:,0],o.new_state
        SHARED.update(key=key,seq=seq,pref=pref,fwd=fwd,rt=rt,rt_ref=rt)      # rt_ref pins the runtime so its id cannot be reused
    return SHARED
class Reader:
    """the unmasked online reader of one condition: its own online suffix cache, the shared natural prefix / forward"""
    def __init__(self,rt,ids0,nch,lg):
        import s3
        self.rt=rt;self.nch=nch;self.lg=lg;self.k=0;S=shared(rt,ids0,nch);self.seq,self.pref,self.fwd=S['seq'],S['pref'],S['fwd']
        self.st=s3.clone_state(rt.state_suffix);self.nll=np.zeros((nch,CH),np.float32);self.valid=np.zeros((nch,CH),bool)
    def step(self,m):
        """NLL of chunk self.k with weights m (before its update), then carry the online state"""
        k=self.k;assert k<self.nch,('more reader steps than chunks',k)
        rt=self.rt
        with rt.mesh:
            c=rt.chunk(self.seq,k);nll,st=self.fwd(m,self.st,c,self.pref[k*CH:(k+1)*CH])
        self.nll[k]=np.asarray(nll,np.float32);self.valid[k]=np.asarray(c.loss_masks,bool);self.st=st;self.k+=1
        if self.k==self.nch:self.st=None;self.pref=None      # finished: release the device state of this reader
def world(seed):
    import e55_run as R55,e57_syn_pass as SP,e57_oracle_run as OR,gen_facts as G,e59_u12 as U,e59_leak_probe as LP
    U.install();cell=U.CELL;ci=OR.register_cell(cell);enc,w,tf=R55.build(SP.synth_args(seed,cell),seed,read_apps=set(ci['read_apps']),arms=['NAT']);S=R55.streams(w,enc);ids0,sha=S['A']
    tk=LP.tk_load();ap,miss,tot=LP.answer_positions(w,tk,w['n_chunks']);assert miss==0;return w,np.asarray(ids0),sha,ap
def run(a):
    lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);arms=[x for x in a.arms.split(',') if x];t_all=time.monotonic()
    w,ids0,sha,ap=world(seed);NCH=a.nch;M=class_masks(w['chunks'],ap,NCH);np.savez_compressed(out/f'onlinenll_classes_s{seed}.npz',**M)
    READ={}
    def save(arm,R,extra=None):
        assert R.k==NCH,(arm,'reader steps',R.k,'chunks',NCH)
        np.savez_compressed(out/f'onlinenll_{arm}_s{seed}.npz',nll=R.nll,valid=R.valid)
        res=dict(seed=seed,arm=arm,nch=NCH,stream_sha=sha,classes=summarize(R.nll,R.valid,M),**(extra or {}));json.dump(res,open(out/f'onlinenll_{arm}_s{seed}.json','w'))
        lg(f'seed {seed} {arm}: online NLL (before update) all {res["classes"]["all"]["mean"]:.4f} fact {res["classes"]["fact"]["mean"]:.4f} answer {res["classes"]["ans"]["mean"]:.4f} bg {res["classes"]["bg"]["mean"]:.4f}')
        READ[arm]=R.nll
    if arms==['NOTTT']:
        import e55_run as R55,e57_natmask_run as NM,e57_qband_run as QR
        NM.register_engine();QR.K0=0;NM.K0=0;LD,_s3,_C=R55.lab();rt=LD.Runtime();R=Reader(rt,ids0,NCH,lg)
        for k in range(NCH):R.step(rt.base)
        save('NOTTT',R);lg('done',f'{time.monotonic()-t_all:.0f}s');return
    import e55_iso as ISO
    orig=ISO.Iso55.set_inner;RD=[]
    def set_inner(self,m,newp):
        onl=getattr(self,'_onl',None)      # the reader lives on the Iso55 instance of the arm (no id() keys: a freed instance's id can be reused by the next arm)
        if onl is None:
            arm=pathlib.Path(str(self.save_dir)).name.split('_',1)[1];onl=(arm,Reader(self.rt,ids0,NCH,lg));self._onl=onl;RD.append(onl);lg(f'  online reader for {arm}: natural full-stream prefix ready')
        onl[1].step(m);return orig(self,m,newp)
    ISO.Iso55.set_inner=set_inner
    if arms==['ISO1']:
        import e59_cbo as CB
        CB.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=a.expo,save_final=False,selftest=False,check=False,arms='ISO1',base_dir='experiments/exp07_write_ladder/kvmulti'))
        r=json.load(open(out/f'cbo_s{seed}.json'));assert all(e['n_packed']==1 for e in r['arms']['ISO1']['steps']),'ISO1: one packed step per chunk is required for the reader hook'
    else:
        assert set(arms)<={'NAT','P0s','P1s'},arms
        import e59_kvmulti as KV,e59_kvpos2 as KP
        KP.CONDS['NAT']=('nat','NAT');KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0'}[x] for x in arms}
        KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=a.expo,save_final=False,selftest=False))
    ISO.Iso55.set_inner=orig
    wr=json.load(open(out/(f'cbo_s{seed}.json' if arms==['ISO1'] else f'kvmulti_s{seed}.json')))
    assert sorted(x[0] for x in RD)==sorted(arms),('one reader per arm expected',[x[0] for x in RD],arms);bad=None
    for arm,R in RD:      # save every arm first, then fail on the check (a failed check must not lose the NLL of the other arms)
        ex={}
        if arm=='NAT':
            ce=np.asarray([s['ce'] for s in wr['arms']['NAT']['steps']]);rn=np.asarray([R.nll[k][R.valid[k]].mean() for k in range(NCH)]);d=np.abs(ce-rn);ex['check_nat_reader_vs_write_ce']=dict(max_abs=float(d.max()),mean_abs=float(d.mean()),first=d[:4].tolist(),tol=a.nat_tol,ok=bool(d.max()<=a.nat_tol))
            lg(f'  check NAT: reader NLL vs write CE per chunk: max abs {d.max():.4f}, mean {d.mean():.5f} (tol {a.nat_tol})')
            if not (d.max()<=a.nat_tol):bad=('the online reader does not reproduce the NAT write CE',ex)
        save(arm,R,ex)
    assert bad is None,bad
    lg('done',f'{time.monotonic()-t_all:.0f}s')
def compare(a):
    """after the runs: chunk-0 identity of the readers (vs NOTTT, max abs <= 1e-3), reproduction of the stored runs (W0 R1 and R1 dS at the shared exposures, max abs <= --repro-tol; per-chunk write gnorm / CE reported); a missing file or a failed check -> exit 1"""
    out=pathlib.Path(a.out);REP={};fail=[]
    for s in [int(x) for x in a.seeds.split(',')]:
        r={'missing':[]};nl={}
        for arm in ('NOTTT','NAT','P0s','P1s','ISO1'):
            f=out/f'onlinenll_{arm}_s{s}.npz'
            if f.exists():z=np.load(f);nl[arm]=z['nll'][0][z['valid'][0]]
            else:r['missing'].append(str(f))
        if 'NOTTT' in nl:
            r['chunk0_reader_vs_NOTTT_max_abs']={k:float(np.abs(v-nl['NOTTT']).max()) for k,v in nl.items() if k!='NOTTT'}
            fail+=[f's{s} chunk-0 {k} vs NOTTT {v:.2e}' for k,v in r['chunk0_reader_vs_NOTTT_max_abs'].items() if not (v<=1e-3)]
        kv=out/f'kvmulti_s{s}.json';cb=out/f'cbo_s{s}.json'
        refs={'NAT':(kv,pathlib.Path(a.nat_ref)/f'kvmulti_s{s}.json'),'P0s':(kv,pathlib.Path(a.p_ref)/f'kvmulti_s{s}.json'),'P1s':(kv,pathlib.Path(a.p_ref)/f'kvmulti_s{s}.json'),'ISO1':(cb,pathlib.Path(a.iso_ref)/f'cbo_s{s}.json')}
        for arm,(new,old) in refs.items():
            miss=[str(x) for x in (new,old) if not x.exists()]
            if miss:r['missing']+=miss;continue
            jn,jo=json.load(open(new)),json.load(open(old))
            if arm not in jn['arms'] or arm not in jo['arms']:r['missing'].append(f'{arm} not in {new} / {old}');continue
            A={e:np.asarray(v['dS1']) for e,v in jn['arms'][arm]['reads'].items()};B={e:np.asarray(v['dS1']) for e,v in jo['arms'][arm]['reads'].items()}
            sh=sorted(set(A)&set(B),key=int);w0=float(np.abs(np.asarray(jn['W0_R1'])-np.asarray(jo['W0_R1'])).max());dd={e:float(np.abs(A[e]-B[e]).max()) for e in sh}
            stp=lambda j:[(x['steps'][0] if 'steps' in x and isinstance(x['steps'],list) else x) for x in j['arms'][arm]['steps']]
            sn,so=stp(jn),stp(jo);n=min(len(sn),len(so))
            g=[abs(sn[k]['gnorm']-so[k]['gnorm'])/max(abs(so[k]['gnorm']),1e-30) for k in range(n)];c=[abs(sn[k]['ce']-so[k]['ce']) for k in range(n)]
            r[f'repro_{arm}']=dict(ref=str(old),W0_max_abs=w0,dS_max_abs=dd,shared=sh,steps_compared=n,gnorm_rel_max=float(max(g)) if g else None,ce_abs_max=float(max(c)) if c else None)
            if not sh:fail.append(f's{s} {arm}: no shared exposure with the reference')
            fail+=[f's{s} {arm} W0 R1 {w0:.3e}'] if not (w0<=a.repro_tol) else []
            fail+=[f's{s} {arm} e{e} dS {v:.3e}' for e,v in dd.items() if not (v<=a.repro_tol)]
        fail+=[f's{s} missing {m}' for m in r['missing']]
        REP[s]=r;print(s,json.dumps(r),flush=True)
    REP['fail']=fail;REP['repro_tol']=a.repro_tol;json.dump(REP,open(out/'onlinenll_compare.json','w'),indent=1)
    if fail:print('ONLINE NLL COMPARE FAILED:',fail,flush=True);sys.exit(1)
    print('ONLINE NLL COMPARE OK',flush=True)
def selftest():
    chunks=[{'sents':[dict(fact=0,start=3,end=8),dict(fact=20,start=10,end=14)]},{'sents':[dict(fact=1,start=0,end=4)]}]
    ap=[[dict(fact=0,place=[6,7]),dict(fact=20,place=[12])],[dict(fact=1,place=[2,3])]]
    M=class_masks(chunks,ap,2)
    assert M['fact'][0,2:7].all() and not M['fact'][0,1] and not M['fact'][0,7] and M['fact'][0,9:13].all() and M['fact_read'][0,2:7].all() and not M['fact_read'][0,9:13].any()
    assert M['ans'][0,5] and M['ans'][0,6] and M['ans'][0,11] and M['ans_read'][0,5] and not M['ans_read'][0,11]
    assert M['fact'][0,CH-1] and M['fact'][1,0:3].all() and M['ans'][1,1] and M['ans'][1,2] and (M['bg']==~M['fact']).all()
    nll=np.ones((2,CH),np.float32);v=np.ones((2,CH),bool);v[1,-1]=False;s=summarize(nll,v,M);assert abs(s['all']['mean']-1)<1e-9 and s['all']['n'][1]==CH-1
    print('e59_onlinenll selftest ok: token classes (index i predicts token i+1, chunk boundary), summaries')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT,P0s,P1s');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--expo',default=EXPO);ap_.add_argument('--nat-tol',type=float,default=0.05)
    ap_.add_argument('--compare',action='store_true');ap_.add_argument('--seeds',default='231,232,233,234');ap_.add_argument('--nat-ref',default='experiments/exp07_write_ladder/nat_pod');ap_.add_argument('--p-ref',default='experiments/exp07_write_ladder/kvmulti');ap_.add_argument('--iso-ref',default='experiments/exp07_write_ladder/redo1/iso1');ap_.add_argument('--repro-tol',type=float,default=0.05);ap_.add_argument('--selftest',action='store_true');a=ap_.parse_args()
    if a.selftest:selftest()
    elif a.compare:compare(a)
    else:run(a)
