"""True NAT stream on the U12 ladder world (job 1371 'nat'; GPU; NEW file, wrapper of e59_kvmulti.py which stays UNCHANGED; implementation thread 11/30; Hans 11/30 01:30 KST "진짜 NAT도 넣자"; EXPLORATORY). NAT = the 1348 stream with NO write mask at all (natural keep: every row sees the whole 8-chunk window and its own chunk; carried K,V natural), same world (U12, 128 chunks), seeds, clipped SGD, natural clip, lr, reads (R1 16 x 16: 12 exposed + 4 never exposed, at 8/16/32/64/96/128; R2 at 128 as kvmulti writes it) and --save-final; the 8-chunk window reads R8 / R8m / R8a follow with e59_win8read.py on the final weights. Checks: the chunk-0 write equals 1348 P1s (no window yet); the keep of NAT is the natural 1-D keep (no hidden cell) at every chunk.
  python3 e59_nat.py --seed 231 --out O [--nch 128] [--check] | --selftest"""
import sys,json,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
def selftest():
    import e59_kvpos2 as KP,e59_shadow as SH
    KP.CONDS['NAT']=('nat','NAT');uv=SH.mk_uv(KP.CONDS['NAT'],{'chunks':[]},0,lambda *x:None);base=np.ones(9*1024,bool);base[:3000]=False;kp,_=uv.keep(9,None,None,None,None,base);assert kp.ndim==1 and (kp==base).all()
    print('e59_nat selftest ok: the NAT keep is the natural 1-D keep (nothing hidden)')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--expo',default='8,16,32,64,96,128');ap_.add_argument('--selftest',action='store_true');ap_.add_argument('--check',action='store_true');ap_.add_argument('--base-dir',default='experiments/exp07_write_ladder/kvmulti');a=ap_.parse_args()
    if a.selftest:selftest();sys.exit(0)
    import e59_kvmulti as KV,e59_kvpos2 as KP
    KP.CONDS['NAT']=('nat','NAT');KV.ARMS={'NAT':'NAT'};out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    KV.run(argparse.Namespace(seed=a.seed,out=str(out),nch=a.nch,expo=a.expo,save_final=True,selftest=False))
    r=json.load(open(out/f'kvmulti_s{a.seed}.json'));b=json.load(open(pathlib.Path(a.base_dir)/f'kvmulti_s{a.seed}.json'));s=r['arms']['NAT']['steps'];sb=b['arms']['P1s']['steps']
    CHK=dict(chunk0_gnorm=s[0]['gnorm'],chunk0_gnorm_P1s=sb[0]['gnorm'],chunk1_gnorm=s[1]['gnorm'],chunk1_gnorm_P1s=sb[1]['gnorm'],diverged=r['arms']['NAT']['diverged']);json.dump(CHK,open(out/f'nat_checks_s{a.seed}.json','w'));print('NAT CHECKS',CHK,flush=True)
    if a.check:assert abs(CHK['chunk0_gnorm']-CHK['chunk0_gnorm_P1s'])<=1e-5*CHK['chunk0_gnorm_P1s'] and abs(CHK['chunk1_gnorm']-CHK['chunk1_gnorm_P1s'])>1e-6 and not CHK['diverged'],('NAT check',CHK)
