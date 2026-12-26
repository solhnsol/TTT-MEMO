"""[b: Hans 12/26 KST additions "접근 가능한 동일 사실의 평균 개수, 접근 가능한 다른 사실의 평균 개수, 가장 가까운 동일 사실까지의 거리 분포": per fact-sentence query, the number of DISTINCT earlier same-fact sentences and of distinct earlier other-fact sentences with at least one visible (query, key) pair under the band, and the distribution of the distance to the nearest earlier same-fact token (quantiles and bins); NEW file = e61_wsweep_access.py (unchanged) + these; jobs 1406b / 1407b]
Actual access ratios of the update-window sweep on the U12 (BindBench) stream (job 1406 'wsweep'; Hans 12/26 KST "실제 동일 사실 및 다른 사실의 접근 가능 비율"; CPU, no model; NEW file; implementation thread 12/26; descriptive).
For the fact-sentence rows (query tokens) of chunk k and every key token of an EARLIER fact sentence that the natural update forward can see (distance 0 < d < 8192, window and current chunk), the share of (query, key) pairs that the band ALLQ<W> keeps visible (d < W), separately for keys of the SAME fact, of the OTHER read facts (U1) and of the extra facts (U2); per sentence, the share of sentences whose NEAREST earlier same-fact mention is visible (min pair distance < W) and the mean number of earlier same-fact sentences with any visible token; the gap (tokens) between a sentence and the previous mention of its fact. Chunks k = 7, 15, ..., 127 (the read points), seeds 231-238; seed mean [min, max].
  python3 e61_wsweep_access.py [--seeds 231,...] [--out FILE]"""
import sys,os,pathlib,json
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')];OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
WS=(64,256,512,768,1024,2048,4096,8192);CH=1024;NAT=8192;NREAD=16
def world_chunks(seed,fq=False):
    if fq:
        import fq_e2e as FE;FE.install()
    import e59_onlinenll as ON
    w,ids,sha,ap=ON.world(seed);return w['chunks'],len(w['facts'])
def access(chunks,ks,nread=NREAD):
    sp=[(r,int(s['fact']),r*CH+int(s['start']),r*CH+int(s['end'])) for r,c in enumerate(chunks) for s in c['sents']]
    acc={c:np.zeros((len(WS),2)) for c in ('same','U1','U2')};near=np.zeros(len(WS));nvis=np.zeros(len(WS));novis=np.zeros(len(WS));ns=0;gaps=[]
    for k in ks:
        Q=[s for s in sp if s[0]==k];Kk=[s for s in sp if k-8<=s[0]<=k]
        for (_,fq,a0,a1) in Q:
            q=np.arange(a0,a1);ns+=1;prev=[]
            for (rk,fk,b0,b1) in Kk:
                if b0>=a0:continue
                d=q[:,None]-np.arange(b0,b1)[None,:];d=d[(d>0)&(d<NAT)]
                if d.size==0:continue
                cls='same' if fk==fq else ('U1' if fk<nread else 'U2')
                for i,W in enumerate(WS):acc[cls][i]+=(int((d<W).sum()),d.size)
                if cls=='same':prev.append(int(d.min()))
                else:
                    for i,W in enumerate(WS):novis[i]+=int(d.min())<W
            if prev:
                gaps.append(min(prev))
                for i,W in enumerate(WS):near[i]+=min(prev)<W;nvis[i]+=sum(x<W for x in prev)
    return {c:(acc[c][:,0]/np.maximum(acc[c][:,1],1)).tolist() for c in acc}|dict(nearest=(near/ns).tolist(),n_prev_visible=(nvis/ns).tolist(),n_other_visible=(novis/ns).tolist(),gaps=gaps,gap_mean=float(np.mean(gaps)),gap_median=float(np.median(gaps)),n_sent=ns)
def main(fq=False):
    R={}
    for s in SL:
        ch,nf=world_chunks(s,fq);R[s]=access(ch,range(7,128,8),NREAD)
        pr(f'  seed {s}: same-fact visible pair share {[round(x,4) for x in R[s]["same"]]}; gap to the previous mention mean {R[s]["gap_mean"]:.0f} median {R[s]["gap_median"]:.0f} tokens')
    pr(f'\n== seed mean [min, max] over {len(SL)} seeds; columns W = {WS} (8192 = NAT)')
    for key,lab in (('same','same-fact keys: visible (query, key) pair share'),('U1','other READ-fact keys (U1): visible pair share'),('U2','extra-fact keys (U2): visible pair share'),('nearest','sentences whose nearest earlier same-fact mention is visible'),('n_prev_visible','earlier SAME-fact sentences with a visible token (mean count per fact sentence)'),('n_other_visible','earlier OTHER-fact sentences (U1 + U2) with a visible token (mean count per fact sentence)')):
        M=np.asarray([R[s][key] for s in SL]);pr(f'  {lab}:');pr('    '+' | '.join(f'W{W} {M[:,i].mean():.4f} [{M[:,i].min():.4f},{M[:,i].max():.4f}]' for i,W in enumerate(WS)))
    G=np.concatenate([np.asarray(R[s]['gaps']) for s in SL]);q=np.percentile(G,[0,5,25,50,75,95,100]);pr(f'  distance to the NEAREST earlier same-fact token (tokens; all fact sentences of chunks 7..127 every 8, all seeds, n = {len(G)}): min {q[0]:.0f} | p5 {q[1]:.0f} | p25 {q[2]:.0f} | median {q[3]:.0f} | p75 {q[4]:.0f} | p95 {q[5]:.0f} | max {q[6]:.0f}');ed=[0,64,256,512,768,1024,1280,1536,2048,4096,8192];h=np.histogram(G,bins=ed)[0];pr('    share per bin: '+' | '.join(f'[{a},{b}) {c/len(G):.3f}' for a,b,c in zip(ed,ed[1:],h)))
    pr(f'  gap between a fact sentence and the previous mention of its fact (tokens): mean {np.mean([R[s]["gap_mean"] for s in SL]):.0f}, median {np.mean([R[s]["gap_median"] for s in SL]):.0f}')
    if OUT:open(OUT,'w').write('\n'.join(L)+'\n');json.dump({str(s):{k:v for k,v in R[s].items() if k!='gaps'} for s in SL},open(os.path.splitext(OUT)[0]+'.json','w'))
if __name__=='__main__':
    pr(f'Access ratios of the band ALLQ<W> in the update forward, {"FictionalQA web-v2" if "--fq" in a else "U12 BindBench"} stream, seeds {SL}, chunks 7..127 every 8')
    main('--fq' in a)
