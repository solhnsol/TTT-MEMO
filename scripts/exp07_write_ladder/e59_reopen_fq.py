"""E2E x FictionalQA re-open contrast RS - RO (job 1396 'reopen_fq'; coordinator 12/21 for Hans's 12/22 seminar table: the 1370-type reopen RS - RO at e64 on E2E x FQA; GPU; NEW file, e59_early1.py / fq_e2e.py and every other file UNCHANGED; implementation thread 12/21; descriptive, no threshold).
= job 1370 (e59_early1.py arms RS / RO on the L2b condition: P1d carried window by the D rule, loss over the read-fact sentence tokens, current chunk reduced to the isolated read sentences; the rows of each read-fact sentence see again ONE earlier sentence per window chunk: RS = the fact's own earlier mention, RO = read fact (f + 1 + c mod 15) mod 16) run on the FQ web worlds 211-218 through fq_e2e.install (FQ world file, fq_items2 items = own gold + 11 seeded other golds + 4 never-exposed controls, answer positions of the world file). FQ has 16 facts, all read, every fact exactly once per chunk, so RS / RO are defined as in U12; RD (decoy = extra facts 16-31) does not exist in FQ and L2b is left out (time; RS - RO is the asked contrast).
One textual change to the loaded e59_early1 source: the comparison with the stored 1348 P1s run (chunk-0 gradient norm / CE) is skipped when no such run exists (none for FQ); every other check of --check stays (loss positions = read-fact sentence positions, chunk-0 write not diverged, RS and RO give different chunk-1 writes).
64 chunks, R1 (BOS + SQuAD 8192) 16 x 16 at 8 / 16 / 32 / 48 / 64. MAIN = e64 R1 matched binding RS - RO (e59_reopen_analyze.py, unchanged; E2E x U12 1370: -1.732 [-2.011, -1.453] 8/8).
  python3 e59_reopen_fq.py --seed 211 --out O [--nch 64] [--expo 8,16,32,48,64] [--arms RS,RO] [--check] [--save-final] | --selftest [--seeds 211,...]"""
import sys,json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;WIN=NW*CH;NREAD=16
PATCHES=(("r=json.load(open(out/f'kvmulti_s{a.seed}.json'));b=json.load(open(pathlib.Path(a.base_dir)/f'kvmulti_s{a.seed}.json'));sb=b['arms']['P1s']['steps']",
          "r=json.load(open(out/f'kvmulti_s{a.seed}.json'));_bp=pathlib.Path(a.base_dir)/f'kvmulti_s{a.seed}.json';sb=json.load(open(_bp))['arms']['P1s']['steps'] if _bp.exists() else [{'gnorm':None,'ce':None}]"),
         ("for arm in a.arms.split(','):assert abs(CHK[arm]['chunk0_gnorm']-CHK[arm]['chunk0_gnorm_P1s'])>1e-4 and not CHK[arm]['diverged'],('chunk-0 write equals P1s or diverged',arm,CHK[arm])",
          "for arm in a.arms.split(','):assert (CHK[arm]['chunk0_gnorm_P1s'] is None or abs(CHK[arm]['chunk0_gnorm']-CHK[arm]['chunk0_gnorm_P1s'])>1e-4) and not CHK[arm]['diverged'],('chunk-0 write equals P1s or diverged',arm,CHK[arm])"))
def early1_source():
    src=open(HERE/'e59_early1.py').read()
    for old,new in PATCHES:assert src.count(old)==1,('e59_early1.py changed: patch point gone',old[:60]);src=src.replace(old,new)
    return src
def selftest(seeds):
    """CPU, no model: on every FQ world the RS / RO re-opened cells of chunks 1 / 9 / 40 / 63 are exactly the chosen sentence (own fact / the RO fact) per earlier window chunk, only for the read-fact sentence rows (from the token before the sentence), nothing else differs from L2b; the loss positions are the read-fact sentence positions; the read items follow the kvpos2 candidate rule that e59_reopen_analyze uses (_cands); the patched e59_early1 source compiles"""
    import fq_e2e as FE,e59_early1 as E1,e59_u12 as U,types
    G=FE.install();compile(early1_source(),'e59_early1.py','exec');E1.selftest()
    for seed in seeds:
        import e55_run as R55,gen_facts as GF
        enc,w,tf=R55.build(types.SimpleNamespace(seed=seed),seed,read_apps={8,16,32,48,64},arms=['NAT']);ch=w['chunks'];assert len(w['facts'])==NREAD
        assert all(sorted(int(x['fact']) for x in c['sents'])==list(range(NREAD)) for c in ch[:64]),'every fact exactly once per chunk'
        UX=GF.fresh_places(w,enc,4);items=FE.fq_items2(w,UX)
        for f,it in enumerate(items):
            import random;r=random.Random(f"kvpos2|{seed}|{f}");oth=[h for h in range(16) if h!=f];r.shuffle(oth);assert it['cand_fact'][:12]==[f]+oth[:11] and it['gold_idx']==0,('candidate order differs from the analysis rule',seed,f)
        uv=U.uv_for('SAME_U1U2',ch);base=np.ones(WIN+CH,bool);m=E1.loss_positions(ch,64)
        for k in range(64):assert int(m[k*CH:(k+1)*CH].sum())==sum(b-max(a-1,0)-1 for a,b in E1.read_spans(ch[k]))
        for k in (1,9,40,63):
            kp0,_=uv.keep(k,None,None,None,None,base);L2b=E1.keep_L(kp0,ch[k],'L2b')
            for kind,nm in (('self','RS'),('other','RO')):
                kr,_=E1.KeepL(uv,ch,nm).keep(k,None,None,None,None,base);d=kr&~L2b;assert not (L2b&~kr).any(),'re-open only adds cells'
                rows=np.zeros(CH,bool)
                for x in ch[k]['sents']:rows[max(int(x['start'])-1,0):int(x['end'])]=True
                assert not d[~rows].any(),'only read-fact sentence rows'
                for x in ch[k]['sents']:
                    f=int(x['fact']);a0=max(int(x['start'])-1,0);b=int(x['end']);cols=set(np.flatnonzero(d[a0:b].any(0)).tolist())
                    exp=set()
                    for c in range(max(0,k-NW),k):
                        g=f if kind=='self' else (f+1+(c%15))%NREAD;sp=[(int(y['start']),int(y['end'])) for y in ch[c]['sents'] if int(y['fact'])==g];assert len(sp)==1;off=(c-k+NW)*CH;exp|=set(range(off+sp[0][0],off+sp[0][1]))
                    assert cols==exp,('re-opened cells are not the chosen sentences',seed,k,f,kind,len(cols),len(exp))
                    assert kind=='self' or all((f+1+(c%15))%NREAD!=f for c in range(max(0,k-NW),k))
        print(f'FQ world {seed}: 16 facts once per chunk (64 chunks), candidate rule = kvpos2 (_cands), loss positions = read-fact sentences, RS / RO re-opened cells exact at chunks 1 / 9 / 40 / 63',flush=True)
    print('e59_reopen_fq selftest ok',flush=True)
def main():
    if '--selftest' in sys.argv:
        s=sys.argv[sys.argv.index('--seeds')+1] if '--seeds' in sys.argv else '211,212,213,214,215,216,217,218';return selftest([int(x) for x in s.split(',')])
    import fq_e2e as FE
    FE.install();g={'__name__':'__main__','__file__':str(HERE/'e59_early1.py')};exec(compile(early1_source(),str(HERE/'e59_early1.py'),'exec'),g)
if __name__=='__main__':main()
