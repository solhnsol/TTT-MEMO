"""Amount-matched hiding on E2E 3B Books 128K x FictionalQA web-v2 worlds 211-218 (job 1409 'fqmatch'; Hans 12/27 KST "B로 진행 ... NAT / POWN / RANDOM / OTHER ... 사전 지정 주 평가: e128 R1 matched Binding, POWN vs RANDOM, POWN vs OTHER, Holm"; GPU; NEW file, no existing file is edited; implementation thread 12/27).
Runs scripts/exp07_write_ladder/e61_viscand.py (job 1404, unchanged) through fq_e2e.install() (job 1380, unchanged) and the FQ place table of e61_fqcand.py, as the window sweep 1407b did, with these changes in THIS process only (each must match exactly once):
  (1) write arms POWN (e59_hidearms 'SAME' = e59_u12.SetHideUV(chunks, False, False), unchanged), RANDM and OTHM (e62_matched_masks.py: per row the same number of hidden keys as POWN, in the same earlier chunks; RANDM = background tokens near the own span, OTHM = tokens of other-fact sentences, mainly one partner fact); NAT = the e59_kvmulti NAT arm (rerun only in the smoke; the 1407b NAT of the same code is reused for the analysis);
  (2) e59_kvmulti runs with save_final = True; (3) no stream candidate scoring (--cand-points 999).
Same engine, loss (whole chunk), clipped SGD, natural clip, learning rate, 128 updates, K0 = 0, same stream per world; the reader (common original window, weights right before each update) reads ORIG / OWN / OTHER / ALL at k = 7..127 every 8; R1 at 1, 2, 4, 8, 16, 32, 64, 96, 128.
  python3 e62_fqmatch.py run --seed 211 --out O --arms POWN,RANDM,OTHM [--nch 128]
  python3 e62_fqmatch.py selftest      CPU: patch points, the arms' keeps through the run's mask factory = e62_matched_masks / SetHideUV, per-row counts equal POWN"""
import sys,os,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fq_e2e as FE
MM=('RANDM','OTHM')
PATCHES=[
 ("KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=False,selftest=False))","KV.run(argparse.Namespace(seed=seed,out=str(out),nch=NCH,expo=ON.EXPO,save_final=True,selftest=False))"),
 ("assert set(arms)<={'NAT','P0s','P1s','POWN'},arms","assert set(arms)<={'NAT','P0s','P1s','POWN','RANDM','OTHM'},arms"),
 ("KP.CONDS['POWN']=('ha','SAME');","KP.CONDS['POWN']=('ha','SAME');KP.CONDS.update({'RANDM':('mm','RANDM'),'OTHM':('mm','OTHM')});"),
 ("KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0','POWN':'POWN'}[x] for x in arms}","KV.ARMS={x:{'NAT':'NAT','P0s':'SAMEVIS','P1s':'C0','POWN':'POWN','RANDM':'RANDM','OTHM':'OTHM'}[x] for x in arms}"),
]
def load_viscand():
    src=open(HERE/'e61_viscand.py').read()
    for old,new in PATCHES:
        assert src.count(old)==1,('e61_viscand.py changed: patch point missing or not unique',old);src=src.replace(old,new)
    g={'__name__':'e61_viscand_fqmatch','__file__':str(HERE/'e61_viscand.py')};exec(compile(src,str(HERE/'e61_viscand.py'),'exec'),g);return g
def install_mk_uv():
    import e59_shadow as SH,e62_matched_masks as M,e59_leak_probe as LP
    orig=SH.mk_uv
    def mk_uv(spec,w,seed,lg):
        if isinstance(spec,tuple) and spec[0]=='mm':
            ap,miss,_=LP.answer_positions(w,LP.tk_load(),w['n_chunks']);assert miss==0;A=M._ap_dict(ap,w['n_chunks'])
            return {'RANDM':M.RandMatchUV,'OTHM':M.OtherMatchUV}[spec[1]](w['chunks'],seed,log=lg,answer_pos=A)
        return orig(spec,w,seed,lg)
    SH.mk_uv=mk_uv
def prep():
    FE.install();import e61_fqcand as FQC
    V=load_viscand();FQC.V=V;V['place_table']=FQC.place_table;V['cand_table']=FQC.cand_table;install_mk_uv();return V
def selftest():
    V=prep();import e59_shadow as SH,e59_onlinenll as ON,e59_kvpos2 as KP,e59_u12 as U,e62_matched_masks as M,e59_leak_probe as LP
    CH,WIN=V['CH'],V['WIN']
    for s in range(211,219):
        w,ids,sha,ap=ON.world(s);A=M._ap_dict(ap,128)
        P=SH.mk_uv(('ha','SAME'),w,s,lambda *x:None);R=SH.mk_uv(('mm','RANDM'),w,s,lambda *x:None);O=SH.mk_uv(('mm','OTHM'),w,s,lambda *x:None)
        R2=M.RandMatchUV(w['chunks'],s,answer_pos=A);O2=M.OtherMatchUV(w['chunks'],s,answer_pos=A);P2=U.SetHideUV(w['chunks'],False,False,K0=0,log=lambda *x:None)
        for k in (0,5,63,127):
            b=(k*CH-WIN+np.arange(WIN+CH))>=0;kp=np.asarray(P.keep(k,None,None,None,None,b)[0])
            assert (kp==P2.keep(k,None,None,None,None,b)[0]).all()
            for X,X2 in ((R,R2),(O,O2)):
                kx=np.asarray(X.keep(k,None,None,None,None,b)[0]);assert (kx==X2.keep(k,None,None,None,None,b)[0]).all() and ((~kx).sum(1)==(~kp).sum(1)).all()
    print('e62_fqmatch selftest ok: patch points applied; POWN / RANDM / OTHM keeps through the run mask factory (8 FQ worlds, chunks 0 / 5 / 63 / 127) equal SetHideUV / e62_matched_masks, per-row hidden counts equal POWN',flush=True)
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'selftest';argv=sys.argv[2:]
    if mode=='selftest':selftest()
    elif mode=='run':
        ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--arms',default='POWN,RANDM,OTHM');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8);ap_.add_argument('--cand-points',default='999');a=ap_.parse_args(argv)
        assert a.cand_points=='999';V=prep();V['run'](a)
    else:raise SystemExit(f'unknown mode {mode}')
