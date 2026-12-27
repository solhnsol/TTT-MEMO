"""Amount- and distance-matched control masks for the own-mention hiding POWN (job 1409 'fqmatch'; Hans 12/27 KST "B로 진행 ... 동일한 양의 문맥을 제거하더라도 제거 대상에 따라 관계 기억의 형성이 달라지는지"; CPU-testable; NEW file; implementation thread 12/27).
All three masks are P-type update-path keeps with the conventions of e59_u12.SetHideUV / e59_hidearms 'SAME' (= POWN): K0 = 0, window of 8 earlier chunks, ONLY the rows of the fact sentences of the current chunk [start, end) are changed, only keys of EARLIER chunks inside the window are hidden, every other row sees everything; the same rows, layers, loss (whole chunk), updates and learning rate in every arm.
  POWN   (e59_u12.SetHideUV(chunks, False, False), unchanged): for the sentence of fact f in chunk k, hide the tokens of f's sentences in the earlier chunks c = k-8 .. k-1 (L_c = length of f's sentence in chunk c, at offset s_c).
  RANDM  per earlier chunk c: hide exactly L_c BACKGROUND tokens of chunk c (no token of any fact sentence and no separator token before a sentence): L_c CONSECUTIVE background tokens in the order of the background tokens (one contiguous run where possible; a run that meets a fact sentence continues after it), the first of them drawn uniformly (rng (world, k, f, c)) among the background tokens within +-TOL tokens of s_c (TOL = 128, widened in steps of 128 if none fits); same count per row as POWN and the same chunk, so the distance of every hidden key differs from the matching POWN key by the start shift only (reported).
  OTHM   per earlier chunk c: hide exactly L_c tokens of OTHER-fact sentences: from the sentence of the partner fact g(f) (ONE other fact per (world, f): drawn (seeded) among the other facts whose sentence is at least as long as f's in >= 50 % of the chunks, balanced so that each fact serves as a partner as evenly as possible); if g's sentence in c is longer, the L_c-token window of it that contains g's answer (centred on it as far as possible); if shorter, all of it plus the missing tokens from the other facts ranked by length coverage (answer-centred), so the count is exact and only other-fact tokens are hidden (the share of tokens NOT from the first partner is reported). Distances follow g's position in chunk c (reported).
Diagnostics (match_report): per (world, chunk, fact) the hidden count of each arm vs POWN, the shift of the hidden span start vs s_c, distance quantiles of the hidden keys to the first row of the sentence, overlaps (RANDM / OTHM never hide own-fact or, for RANDM, any fact token).
  python3 e62_matched_masks.py --selftest [--ds fq] [--out FILE]"""
import sys,pathlib,random
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;NW=8;WIN=NW*CH;TOL=128
def _sent(chunk):return {int(x['fact']):(int(x['start']),int(x['end'])) for x in chunk['sents']}
def _fact_tok(chunk):
    z=np.zeros(CH,bool)
    for x in chunk['sents']:z[max(int(x['start'])-1,0):int(x['end'])]=True      # the separator token before a sentence counts as fact (it predicts the sentence's first token)
    return z
class _Base:
    name='BASE'
    def __init__(s,chunks,seed,log=print,answer_pos=None):s.chunks=chunks;s.seed=int(seed);s.log=log;s.ap=answer_pos;s.cache={}
    def spans(s,k,f):
        """list of (c, a, b) key spans (chunk-local) hidden for the rows of fact f in chunk k; cached"""
        key=(k,f)
        if key not in s.cache:s.cache[key]=s._spans(k,f)
        return s.cache[key]
    def keep(s,k,m,Kc,Vc,ids_k,keep_all):
        base=np.asarray(keep_all,bool);kp=np.broadcast_to(base,(CH,WIN+CH)).copy();n=0;rows=0
        for f,(a,b) in _sent(s.chunks[k]).items():
            rows+=b-a
            for c,x0,x1 in s.spans(k,f):
                off=(c-k+NW)*CH;n+=int(kp[a:b,off+x0:off+x1].sum());kp[a:b,off+x0:off+x1]=False
        if k%16==0:s.log(f'  {s.name} chunk {k}: sentence rows {rows}, hidden pairs {n}')
        return kp,{'uv_arm':s.name,'q_banded':rows,'masked_pairs':n,'sentence_rows':rows,'uv_hidden_tokens':0,'uv_hidden_chunk_tokens':0}
class OwnSpans(_Base):
    """the POWN key spans (for diagnostics; the run uses e59_u12.SetHideUV itself)"""
    name='POWN'
    def _spans(s,k,f):
        out=[]
        for c in range(max(0,k-NW),k):
            sp=_sent(s.chunks[c])
            if f in sp:out.append((c,)+sp[f])
        return out
class RandMatchUV(_Base):
    name='RANDM'
    def _spans(s,k,f):
        out=[]
        for c in range(max(0,k-NW),k):
            sp=_sent(s.chunks[c])
            if f not in sp:continue
            a0,b0=sp[f];L=b0-a0;bgpos=np.nonzero(~_fact_tok(s.chunks[c]))[0];nb=len(bgpos);assert nb>=L,('chunk has fewer background tokens than the sentence',k,f,c,L,nb)
            ok=np.arange(nb-L+1);rng=random.Random(f'RANDM|{s.seed}|{k}|{f}|{c}');tol=TOL;pick=None
            while pick is None:
                cand=ok[np.abs(bgpos[ok]-a0)<=tol]
                if len(cand):pick=int(cand[rng.randrange(len(cand))])
                tol+=TOL
            sel=bgpos[pick:pick+L];brk=np.nonzero(np.diff(sel)>1)[0];st_=np.concatenate([[0],brk+1]);en=np.concatenate([brk+1,[L]])
            for i0,i1 in zip(st_,en):out.append((c,int(sel[i0]),int(sel[i1-1])+1))
        return out
class OtherMatchUV(_Base):
    name='OTHM'
    def __init__(s,chunks,seed,log=print,answer_pos=None):
        super().__init__(chunks,seed,log,answer_pos);F=sorted(_sent(chunks[0]));s.partner={}
        Ls={f:np.asarray([_sent(c)[f][1]-_sent(c)[f][0] for c in chunks]) for f in F};use={g:0 for g in F};order_f=list(F);random.Random(f'OTHM|{s.seed}|order').shuffle(order_f)
        for f in order_f:
            rng=random.Random(f'OTHM|{s.seed}|{f}');cov={g:float((Ls[g]>=Ls[f]).mean()) for g in F if g!=f}
            pool=[g for g in cov if cov[g]>=0.5] or sorted(cov,key=lambda g:-cov[g])[:3]
            m=min(use[g] for g in pool);first=rng.choice(sorted(g for g in pool if use[g]==m));use[first]+=1
            rest=sorted((g for g in cov if g!=first),key=lambda g:(-cov[g],np.abs(Ls[g]-Ls[f]).mean(),g));s.partner[f]=(first,)+tuple(rest)
        s.use=use
    def _ans_window(s,c,g,a,b,L):
        """an L-token window [x0, x0+L) inside g's sentence [a, b) (L <= b - a) containing g's answer, centred on it as far as possible"""
        pp=(s.ap[c].get(g) if s.ap is not None else None) or [a];ctr=(min(pp)+max(pp))//2;x0=min(max(a,ctr-L//2),b-L);return x0
    def _spans(s,k,f):
        out=[];order=s.partner[f]
        for c in range(max(0,k-NW),k):
            sp=_sent(s.chunks[c])
            if f not in sp:continue
            need=sp[f][1]-sp[f][0]
            for g in order:
                if need<=0:break
                a,b=sp[g]
                if b-a>=need:x0=s._ans_window(c,g,a,b,need);out.append((c,x0,x0+need));need=0
                else:out.append((c,a,b));need-=b-a
            assert need==0,('other-fact tokens do not cover the own sentence length',k,f,c)
        return out
def _ap_dict(ap,nch):
    """answer positions per chunk: {fact: [positions]} from the e59_leak_probe format"""
    return [{int(d['fact']):list(d['place']) for d in ap[k]} for k in range(nch)]
def match_report(chunks,seed,ap,ks=range(7,128,8),pr=print):
    A=_ap_dict(ap,len(chunks));own=OwnSpans(chunks,seed);R=RandMatchUV(chunks,seed,answer_pos=A);O=OtherMatchUV(chunks,seed,answer_pos=A);st={'RANDM':dict(dn=[],shift=[],dist=[],g2=0,tot=0,bad=0),'OTHM':dict(dn=[],shift=[],dist=[],g2=0,tot=0,bad=0),'POWN':dict(dist=[])}
    for k in ks:
        for f,(a,b) in _sent(chunks[k]).items():
            ow=own.spans(k,f);no=sum(x1-x0 for _,x0,x1 in ow);q=k*CH+a
            st['POWN']['dist']+=[q-(c*CH+x) for c,x0,x1 in ow for x in range(x0,x1)]
            for nm,M in (('RANDM',R),('OTHM',O)):
                sp=M.spans(k,f);n=sum(x1-x0 for _,x0,x1 in sp);e=st[nm];e['dn'].append(n-no);e['tot']+=n
                e['dist']+=[q-(c*CH+x) for c,x0,x1 in sp for x in range(x0,x1)]
                own_c={c:(x0,x1) for c,x0,x1 in ow}
                for c,x0,x1 in sp:
                    ft=_fact_tok(chunks[c]);sc=_sent(chunks[c])
                    if nm=='RANDM':e['bad']+=int(ft[x0:x1].sum());e['shift'].append(x0-own_c[c][0]) if (c,x0)==next((cc,y0) for cc,y0,_ in sp if cc==c) else None
                    else:
                        ofa,ofb=sc[f];e['bad']+=max(0,min(x1,ofb)-max(x0,ofa));e['shift'].append(x0-own_c[c][0]) if (c,x0) not in [] else None
                        g1=O.partner[f][0];ga,gb=sc[g1]
                        if not (x0>=ga and x1<=gb):e['g2']+=x1-x0
                        assert any(x0>=sa and x1<=sb for sa,sb in sc.values()),('OTHM span outside an other-fact sentence',k,f,c)
    return st
def selftest(ds='fq',out=None):
    L=[];pr=lambda *x:(print(*x,flush=True),L.append(' '.join(str(y) for y in x)))
    if ds=='fq':
        import fq_e2e as FE;FE.install()
    import e59_onlinenll as ON,e59_u12 as U
    seeds=list(range(211,219)) if ds=='fq' else [231,232]
    pr(f'e62_matched_masks selftest ({ds}, worlds {seeds}, chunks 7..127 every 8): per (chunk, fact sentence) the hidden key count vs POWN, start shift vs the own span, distance quantiles of the hidden keys (to the first sentence row), forbidden overlaps')
    AG={nm:dict(dn=[],shift=[],dist=[],g2=0,tot=0,bad=0) for nm in ('RANDM','OTHM')};PD=[]
    for s in seeds:
        w,ids,sha,ap=ON.world(s);ch=w['chunks'];A=_ap_dict(ap,len(ch))
        P=U.SetHideUV(ch,False,False,K0=0,log=lambda *x:None);own=OwnSpans(ch,s);R=RandMatchUV(ch,s,log=lambda *x:None,answer_pos=A);O=OtherMatchUV(ch,s,log=lambda *x:None,answer_pos=A)
        for k in (0,1,9,64,127):
            base=(k*CH-WIN+np.arange(WIN+CH))>=0;kp0,_=P.keep(k,None,None,None,None,base);ko,_=own.keep(k,None,None,None,None,base);kr,_=R.keep(k,None,None,None,None,base);kq,_=O.keep(k,None,None,None,None,base)
            assert (np.asarray(kp0)==ko).all(),('OwnSpans != SetHideUV (POWN)',s,k)
            rows=np.zeros(CH,bool)
            for x in ch[k]['sents']:rows[int(x['start']):int(x['end'])]=True
            for nm,kk in (('RANDM',kr),('OTHM',kq)):
                assert (kk[~rows]==kp0[~rows]).all() and (kk[:,WIN:]==kp0[:,WIN:]).all(),('only sentence rows and only earlier-chunk keys',nm,s,k)
                assert ((~kk).sum(1)==(~kp0).sum(1)).all(),('per-row hidden count != POWN',nm,s,k)
        st=match_report(ch,s,ap)
        for nm in AG:
            for key in ('dn','shift','dist'):AG[nm][key]+=st[nm][key]
            for key in ('g2','tot','bad'):AG[nm][key]+=st[nm][key]
        PD+=st['POWN']['dist'];pr(f'  world {s}: first partner per fact {[O.partner[f][0] for f in sorted(O.partner)]}, times used as partner max {max(O.use.values())}; RANDM / OTHM per-row counts equal POWN at chunks 0 / 1 / 9 / 64 / 127; only sentence rows / earlier-chunk keys changed')
    q=lambda v:' / '.join(f'{x:.0f}' for x in np.percentile(v,[5,25,50,75,95]))
    pr(f'  POWN  hidden-key distance p5/p25/median/p75/p95: {q(PD)} (n keys {len(PD)})')
    for nm,e in AG.items():
        dn=np.asarray(e['dn']);sh=np.asarray(e['shift'])
        pr(f'  {nm:5s} count - POWN per (chunk, sentence): max abs {np.abs(dn).max()} (mean {dn.mean():+.3f}); span start shift vs the own span: mean abs {np.abs(sh).mean():.1f}, p95 abs {np.percentile(np.abs(sh),95):.0f} tokens; hidden-key distance {q(e["dist"])}; KS distance to POWN {__import__("scipy.stats",fromlist=["ks_2samp"]).ks_2samp(e["dist"],PD).statistic:.3f}; forbidden tokens hidden {e["bad"]} ({"any fact token" if nm=="RANDM" else "own-fact token"}); tokens not from the first partner {e["g2"]/max(e["tot"],1):.3f}' if nm=='OTHM' else f'  {nm:5s} count - POWN per (chunk, sentence): max abs {np.abs(dn).max()} (mean {dn.mean():+.3f}); span start shift vs the own span: mean abs {np.abs(sh).mean():.1f}, p95 abs {np.percentile(np.abs(sh),95):.0f} tokens; hidden-key distance {q(e["dist"])}; KS distance to POWN {__import__("scipy.stats",fromlist=["ks_2samp"]).ks_2samp(e["dist"],PD).statistic:.3f}; forbidden (fact / separator) tokens hidden {e["bad"]}')
        assert e['bad']==0,(nm,'forbidden tokens hidden')
    pr('e62_matched_masks selftest ok')
    if out:open(out,'w').write('\n'.join(L)+'\n')
if __name__=='__main__':
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
    if '--selftest' in a:selftest(g('--ds','fq'),g('--out'))
