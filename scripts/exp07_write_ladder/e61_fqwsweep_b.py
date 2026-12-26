"""[b: job 1407b; analyze mode runs e61_wsweep_analyze_b.py (primary endpoint W768 / W1024 with Holm, in-window absolute top-1 / rank, no DCLM); NEW file = e61_fqwsweep.py (unchanged) with that one change]
Update-window sweep on E2E 3B Books 128K x FictionalQA web-v2 worlds 211-218 (job 1407 'fqwsweep'; Hans 12/26 KST "2. E2E × FictionalQA: BindBench 이후 우선 실행합니다. 기본적으로 동일한 Window sweep을 적용하되, FQA의 실제 반복 간격과 접근 가능 비율을 먼저 확인"; GPU; NEW file, no existing file is edited; implementation thread 12/26; EXPLORATORY, W768 / W1024 = validation conditions named before the results).
Access check done before this job (CPU, e61_wsweep_access.py --fq -> experiments/exp12_decomp/wsweep/access_fq.txt): one mention per fact per chunk, gap to the previous mention mean 988 / median 991 tokens, same-fact visible pair share W512 0.016 / W768 0.036 / W1024 0.069 / W2048 0.20, nearest earlier mention visible W768 0.30 / W1024 0.53 / W2048 1.0 = the U12 structure, so the same widths are used.
Everything is the job-1406 code run on the FQ worlds through fq_e2e.install() (job 1380 wrapper, unchanged): e61_wsweep.py (band arms B<W> in the update forward only, NAT, W0 = NOTTT, save_final, no candidate scoring), e61_win8first.py (in-window read, first context chunk hidden from the questions), e61_wsweep_analyze.py; FQ-specific: place_table of e61_fqcand.py (first-token counts with the leading-space rule of the FQ answers; diagnostic only). R1 items = own gold + 11 other world golds + 4 never-exposed control golds (dataset question as prefix). DCLM does not depend on the dataset: the job-1406 DCLM runs are used.
  python3 e61_fqwsweep.py run --seed 211 --out O --arms NAT,B64,B256,B512 | --arms NOTTT
  python3 e61_fqwsweep.py win8 --seed 211 --out O --srcs 'B64=.../kvmulti_s{seed}.json,...' [--k 127]
  python3 e61_fqwsweep.py analyze --dir D --w0-dir D/w0 --seeds 211,... --out FILE
  python3 e61_fqwsweep.py selftest      CPU: FQ worlds load, band keeps on FQ chunks, patch points"""
import sys,os,pathlib,runpy,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fq_e2e as FE
def prep():
    FE.install();import e61_wsweep as WS,e61_fqcand as FQC
    V=WS.load_viscand();FQC.V=V;V['place_table']=FQC.place_table;V['cand_table']=FQC.cand_table;WS.install_mk_uv();return V,WS
def selftest():
    V,WS=prep();import e59_shadow as SH,e57_qband_run as QR,e59_onlinenll as ON
    QR.K0=0;CH,WIN=V['CH'],V['WIN']
    for seed in range(211,219):
        w,ids,sha,ap=ON.world(seed);assert len(w['facts'])==16 and len(w['chunks'])==128
        for W in WS.WIDTHS:
            uv=SH.mk_uv(('band',W),w,seed,lambda *x:None)
            for k in (0,9,127):
                base=(k*CH-WIN+np.arange(WIN+CH))>=0;kp,_=uv.keep(k,None,None,None,None,base);d=np.arange(CH)[:,None]+WIN-np.arange(WIN+CH)[None,:]
                assert (np.asarray(kp,bool)==(base[None,:]&(d>=0)&(d<W))).all(),(seed,W,k)
        T=V['place_table'](w,ids,None if False else __import__('e59_leak_probe').tk_load(),ap,127);assert len({r['fact'] for r in T})==16
    print('e61_fqwsweep selftest ok: 8 FQ worlds, band keeps = distance rule for every W at chunks 0 / 9 / 127, place tables of 16 read facts',flush=True)
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'selftest';argv=sys.argv[2:]
    if mode=='selftest':selftest()
    elif mode=='run':
        ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--arms',default='NAT');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--every',type=int,default=8);ap_.add_argument('--cand-points',default='999');a=ap_.parse_args(argv)
        assert a.cand_points=='999';V,WS=prep();V['run'](a)
    elif mode=='win8':
        FE.install();sys.argv=[str(HERE/'e61_win8first.py')]+argv;runpy.run_path(str(HERE/'e61_win8first.py'),run_name='__main__')
    elif mode=='analyze':
        FE.install();print('JOB 1407b fqwsweep (FictionalQA worlds; the header below is the shared job-1406b analysis code)',flush=True);sys.argv=[str(HERE/'e61_wsweep_analyze_b.py')]+argv;runpy.run_path(str(HERE/'e61_wsweep_analyze_b.py'),run_name='__main__')
    else:raise SystemExit(f'unknown mode {mode}')
