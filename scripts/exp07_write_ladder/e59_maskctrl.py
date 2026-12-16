"""Random-mask control of the P1s - P0s effect (P1 #12, E59 [S1216-MASKCTRL]; Hans 12/16 19:19 KST "R-bg-span ... P0s를 출발점으로", 19:29 KST "응 둘 다 진행해"; GPU; NEW file, e59_kvmulti.py and every mask file UNCHANGED; implementation thread 12/16; EXPLORATORY: seeds, arms, matching rules and metrics fixed before the results, every run reported).
The write run is e59_kvmulti.run (job 1348: U12, E2E 3B, 128 chunks, original clipped SGD, whole-chunk loss, natural recorded window K,V and carried suffix state, R1 at 8/16/32/64/96/128) with ONLY the mask object (uv) replaced. Two new arms, both = the P0s mask (SAMEVIS = OTHERONLY: the sentence rows of chunk k do not see the earlier sentences of the OTHER facts in the 8-chunk window; own earlier mentions stay visible) PLUS, for every sentence row group (fact f of chunk k) and every earlier chunk c in the window, extra hidden keys matched to what P1s (C0 = SAME_U1U2) hides on top of P0s there (the own-fact sentence of chunk c: one contiguous span of length L, centre m):
  RBS = R-bg-span : ONE contiguous span of exactly L BACKGROUND tokens of chunk c (inside one background run; separators count as background, no fact-sentence token), uniform among the fitting positions whose centre is within +-128 of m, else +-256, +-512, whole chunk; if none fits, the longest runs are used (split; counted);
  RBT = R-bg-token: L background tokens of chunk c drawn uniformly within +-256 of m (else the whole chunk).
Random key: random.Random(f'E59maskctrl|{span|token}|{seed}|{k}|{fact}|{c}'). The rows of one sentence share one key set, background rows and the current chunk are untouched (as P0s / P1s), the same mask goes to all 32 layers (prefix_masked + write-step kmask, e55_core.run_stream), K0 = 0. Chunk 0 has no earlier chunk -> the same step as P0s (checked in the smoke).
  python3 e59_maskctrl.py --seed 231 --out O [--arms RBS,RBT] [--nch 128] [--expo 8,16,32,64,96,128]
  python3 e59_maskctrl.py --selftest [--seeds 231,...] [--table FILE]      CPU, no model: brute-force mask checks on every chunk and the matching table (counts, segments, offsets, JS of the query-key distance histograms vs P1s)"""
import sys,os,json,math,random,collections,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;WIN=NW*CH
NEW_ARMS={'RBS':('mc','span'),'RBT':('mc','token')}
def bg_tables(chunks):
    """per chunk: background mask (not in a fact sentence) and background runs [(start, end)]"""
    BG=[];RUNS=[]
    for c in chunks:
        m=np.ones(CH,bool)
        for x in c['sents']:m[int(x['start']):int(x['end'])]=False
        BG.append(m);r=[];st=None
        for i,v in enumerate(m):
            if v and st is None:st=i
            if not v and st is not None:r.append((st,i));st=None
        if st is not None:r.append((st,CH))
        RUNS.append(r)
    return BG,RUNS
def pick(mode,seed,k,f,c,a0,b0,BG,RUNS,stat=None):
    """extra hidden positions (inside chunk c) matched to the own sentence [a0, b0) of fact f in chunk c, for the rows of fact f in chunk k"""
    L=b0-a0;mc=(a0+b0)/2;rng=random.Random(f'E59maskctrl|{mode}|{seed}|{k}|{f}|{c}')
    if mode=='token':
        cand=[i for i in range(max(0,int(mc)-256),min(CH,int(mc)+256)) if BG[c][i]]
        if len(cand)<L:
            cand=[i for i in range(CH) if BG[c][i]]
            if stat is not None:stat['token_whole_chunk']+=1
        return sorted(rng.sample(cand,L))
    fits=[(s_,s_+L) for (ra,rb) in RUNS[c] for s_ in range(ra,rb-L+1)]
    for D in (128,256,512,CH):
        near=[x for x in fits if abs((x[0]+x[1])/2-mc)<=D]
        if near:
            if stat is not None:stat[f'span_D{D}']+=1
            s_,e_=rng.choice(near);return list(range(s_,e_))
    need=L;out=[]
    for ra,rb in sorted(RUNS[c],key=lambda x:x[1]-x[0],reverse=True):
        t=min(need,rb-ra);out+=list(range(ra,ra+t));need-=t
        if need==0:break
    if stat is not None:stat['span_split']+=1
    return sorted(out)
class RandOwnMatchUV:
    """P0s (OTHERONLY, K0 = 0) + random background keys matched to the own-fact earlier sentences that P1s also hides"""
    def __init__(self,chunks,seed,mode,log=print):
        import e57_prevctrl_masks as PM
        assert mode in ('span','token');self.chunks=chunks;self.seed=seed;self.mode=mode;self.log=log;self.p0=PM.OtherPrevFactUV(chunks,K0=0,log=lambda *x:None);self.BG,self.RUNS=bg_tables(chunks);self.stat=collections.Counter();self.name='R'+mode
    def extra(self,k,f):
        """window-key indices hidden on top of P0s for the rows of fact f in chunk k"""
        out=[]
        for c in range(max(0,k-NW),k):
            off=(c-k+NW)*CH
            for x in self.chunks[c]['sents']:
                if int(x['fact'])!=f:continue
                out+=[off+i for i in pick(self.mode,self.seed,k,f,c,int(x['start']),int(x['end']),self.BG,self.RUNS,self.stat)]
        return out
    def keep(self,k,m,Kc,Vc,ids_k,keep_all):
        kp,info=self.p0.keep(k,m,Kc,Vc,ids_k,keep_all);kp=np.array(kp,bool,copy=True);base=np.asarray(keep_all,bool);n=0
        if kp.ndim==1:kp=np.broadcast_to(kp,(CH,WIN+CH)).copy()
        for xq in self.chunks[k]['sents']:
            a,b=int(xq['start']),int(xq['end']);ex=np.asarray(self.extra(k,int(xq['fact'])),np.int64)
            if len(ex):n+=int(kp[a:b][:,ex].sum());kp[a:b,ex]=False
        if k%16==0:self.log(f'  {self.name} chunk {k}: extra hidden (row, key) pairs {n}; placement {dict(self.stat)}')
        info=dict(info);info['uv_arm']=self.name;info['extra_masked_pairs']=n;return kp,info
def install():
    """route the new condition names through e59_shadow.mk_uv (used by e59_kvmulti.run) without editing either file"""
    import e59_shadow as SH,e59_kvpos2 as KP,e59_kvmulti as KM
    if getattr(SH,'_maskctrl',False):return KM
    orig=SH.mk_uv
    def mk(spec,w,seed,lg):
        if isinstance(spec,tuple) and spec[0]=='mc':return RandOwnMatchUV(w['chunks'],seed,spec[1],lg)
        return orig(spec,w,seed,lg)
    SH.mk_uv=mk;SH._maskctrl=True
    for arm,spec in NEW_ARMS.items():KP.CONDS[arm]=spec
    return KM
def selftest(seeds,table=None):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_hidearms as H
    lines=[];pr=lambda *x:(print(*x,flush=True),lines.append(' '.join(str(y) for y in x)))
    def jsd(p,q):
        keys=set(p)|set(q);tp=sum(p.values());tq=sum(q.values());P={k:p.get(k,0)/tp for k in keys};Q={k:q.get(k,0)/tq for k in keys};M={k:(P[k]+Q[k])/2 for k in keys}
        kl=lambda X:sum(v*math.log2(v/M[k]) for k,v in X.items() if v>0);return math.sqrt(max(0,(kl(P)+kl(Q))/2))
    def segs(pos):
        pos=sorted(pos);out=[];s=None
        for x in pos:
            if s is None:s=prev=x
            elif x==prev+1:prev=x
            else:out.append(prev-s+1);s=prev=x
        if s is not None:out.append(prev-s+1)
        return out
    for seed in seeds:
        U.install();enc,w,tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps={16,32,64,128},arms=['NAT']);ch=w['chunks']
        P0=H.uv_for('OTHERONLY',ch,seed,lambda *x:None);P1=U.uv_for('SAME_U1U2',ch,lambda *x:None);R={m:RandOwnMatchUV(ch,seed,m,lambda *x:None) for m in ('span','token')}
        HIST={x:collections.Counter() for x in ('P1s','span','token')};SEG={x:[] for x in ('P1s','span','token')};OFF={x:[] for x in ('span','token')}
        for k in range(128):
            base=(k*CH-WIN+np.arange(WIN+CH))>=0;rows=np.zeros(CH,bool);sent=[(int(x['start']),int(x['end']),int(x['fact'])) for x in ch[k]['sents']]
            for a_,b_,_ in sent:rows[a_:b_]=True
            k0,_=P0.keep(k,None,None,None,None,base);k1,_=P1.keep(k,None,None,None,None,base);k0=np.broadcast_to(k0,(CH,WIN+CH));k1=np.broadcast_to(k1,(CH,WIN+CH))
            h0=~k0&base[None,:];h1=~k1&base[None,:]
            for m,uv in R.items():
                kr,_=uv.keep(k,None,None,None,None,base);hr=~kr&base[None,:]
                assert not (h0&~hr).any(),(seed,k,m,'every key P0s hides stays hidden')
                assert (kr[:,WIN:]==base[None,WIN:]).all(),(seed,k,m,'current chunk visible')
                assert np.array_equal(kr[~rows],np.broadcast_to(base,(int((~rows).sum()),WIN+CH))),(seed,k,m,'background rows untouched')
                for a_,b_,f in sent:
                    assert (hr[a_:b_]==hr[a_][None,:]).all(),(seed,k,m,'rows of a sentence share one key set')
                    ex=hr[a_]&~h0[a_];ex1=h1[a_]&~h0[a_]
                    for c in range(max(0,k-NW),k):
                        sl=slice((c-k+NW)*CH,(c-k+NW+1)*CH);assert ex[sl].sum()==ex1[sl].sum(),(seed,k,m,c,'extra count per earlier chunk = P1s extra')
                        z=np.where(ex[sl])[0];assert all(uv.BG[c][i] for i in z),(seed,k,m,c,'extra keys are background tokens')
                        if k>=8:
                            z1=np.where(ex1[sl])[0];SEG[m]+=[len(segs(z.tolist()))];OFF[m].append(z.mean()-z1.mean())
                            if m=='span':SEG['P1s']+=[len(segs(z1.tolist()))]
                    if k>=8:
                        q=np.arange(a_,b_)+WIN;kx=np.where(ex)[0];k1x=np.where(ex1)[0]
                        HIST[m].update(((q[:,None]-kx[None,:]).ravel()//64).tolist())
                        if m=='span':HIST['P1s'].update(((q[:,None]-k1x[None,:]).ravel()//64).tolist())
            if k==0:
                for m,uv in R.items():kr,_=uv.keep(0,None,None,None,None,base);assert np.array_equal(np.broadcast_to(kr,(CH,WIN+CH)),k0),(seed,m,'chunk 0 = P0s')
        pr(f'seed {seed}: all 128 chunks checked (P0s keys stay hidden, background rows / current chunk untouched, rows of a sentence share keys, extra count per earlier chunk = P1s extra, extra keys are background, chunk 0 = P0s)')
        pr(f'  placement span {dict((k_,v) for k_,v in R["span"].stat.items() if k_.startswith("span"))} | token whole-chunk fallback {R["token"].stat.get("token_whole_chunk",0)}')
        for m in ('span','token'):pr(f'  {m:5s}: segments per earlier chunk mean {np.mean(SEG[m]):.2f} (P1s {np.mean(SEG["P1s"]):.2f}); centre offset vs the own sentence mean {np.mean(OFF[m]):+.1f}, mean |.| {np.mean(np.abs(OFF[m])):.1f}, p90 |.| {np.percentile(np.abs(OFF[m]),90):.0f}; JS distance of the query-key distance histogram (64-token bins) to P1s {jsd(HIST[m],HIST["P1s"]):.4f}')
    pr('e59_maskctrl selftest ok')
    if table:open(table,'w').write('\n'.join(lines)+'\n')
if __name__=='__main__':
    if '--selftest' in sys.argv:
        a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;selftest([int(x) for x in g('--seeds','231').split(',')],g('--table'));sys.exit(0)
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=231);ap_.add_argument('--out');ap_.add_argument('--arms',default='RBS,RBT');ap_.add_argument('--nch',type=int,default=128);ap_.add_argument('--expo',default='8,16,32,64,96,128');ap_.add_argument('--with-p0s',action='store_true',help='also run P0s in the same process (smoke: chunk-0 check)');a=ap_.parse_args()
    KM=install();arms={x:x for x in a.arms.split(',')}
    if a.with_p0s:arms={'P0s':'SAMEVIS',**arms}
    KM.ARMS=arms;a.save_final=False;a.selftest=False;KM.run(a)
