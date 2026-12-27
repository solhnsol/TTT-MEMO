"""Access accounting of the earlier selective write masks (jobs 1380 / 1382: e59_grid V0F / V2F / V3F / V2S, e59_cbo ISO1; V4 defined in e59_grid but not run on FQ) next to the distance band of 1406b / 1407b, in the format of e61_wsweep_access_b (Hans 12/27 KST direction "어떤 문맥을 제거하는가"; coordinator request (a); CPU, no model; NEW file; implementation thread 12/27; descriptive).
Rows = the rows of a fact sentence [a, b) as e59_grid defines them: a-1 .. b-1 (the separator before the sentence predicts its first token). Keys = every earlier token inside the natural window (distance 0 < d < 8192, earlier chunks and the current chunk). Per fact-sentence row, the mean number of HIDDEN keys split into same-fact sentence tokens / other-fact sentence tokens / background tokens; the share of visible same-fact pairs; the number of earlier same-fact and other-fact sentences with at least one visible token; the distance to the nearest VISIBLE earlier same-fact token. Definitions (e59_grid / e59_cbo docstrings and code):
  V0 = NAT: nothing hidden.  V2: earlier same-fact sentences hidden; other facts' sentences and the background visible in their CLEAN state (states computed without any fact-sentence key), a second (write) stream over a clean base stream.  V3: all earlier fact sentences hidden, the background visible in its clean state (single clean forward).  V4: only the own sentence (and its separator) visible.  ISO1: the read-fact sentences as isolated packed rows (own sentence only, no background, no other fact), loss on those sentence tokens only, one step per chunk.  Band W: every row (fact and background) sees only keys at distance < W (natural states).
Loss: F = all chunk tokens (non-fact tokens from the NATURAL forward), S = the fact-sentence tokens only; ISO1 = the read-fact sentence tokens only. Updates: one clipped SGD step per chunk, 128 (ISO1: one packed step per chunk, 128).
  python3 e62_selmask_access.py --ds fq|bb [--out FILE]"""
import sys,os,json,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
DS=g('--ds','fq');OUT=g('--out');L=[]
def pr(*x):s=' '.join(str(y) for y in x);print(s,flush=True);L.append(s)
CH=1024;NAT=8192;NREAD=16
CONDS=('V0','V2','V3','V4','ISO1','B256','B512','B768','B1024','B2048')
def hidden(cond,cls,d):
    """bool: key of class cls (same / other / bg) at distance d hidden for a fact row under cond"""
    if cond=='V0':return np.zeros_like(d,bool)
    if cond=='V2':return np.full(d.shape,cls=='same')
    if cond=='V3':return np.full(d.shape,cls in ('same','other'))
    if cond in ('V4','ISO1'):return np.ones_like(d,bool)
    return d>=int(cond[1:])
def run(seed):
    import e59_onlinenll as ON
    w,ids,sha,ap=ON.world(seed);ch=w['chunks'];nread=NREAD if DS=='bb' else len(w['facts'])
    R={c:dict(h_same=[],h_other=[],h_bg=[],vis_same_share=[],n_same=[],n_other=[],near=[]) for c in CONDS}
    for k in range(7,128,8):
        fact_of=np.full((k+1)*CH,-1);sent_of=np.full((k+1)*CH,-1);sid=0;start={}
        for kk in range(max(0,k-8),k+1):
            for x in ch[kk]['sents']:fact_of[kk*CH+int(x['start']):kk*CH+int(x['end'])]=int(x['fact']);sent_of[kk*CH+int(x['start']):kk*CH+int(x['end'])]=sid;sid+=1
        for x in ch[k]['sents']:
            if int(x['fact'])>=nread:continue
            f=int(x['fact']);a0=k*CH+int(x['start'])-1;b0=k*CH+int(x['end'])-1;own0=k*CH+int(x['start'])-1
            for r in range(a0,b0,4):
                lo=max(0,r-NAT+1);keys=np.arange(lo,own0);d=r-keys
                fo=fact_of[lo:own0];cls=np.where(fo==f,'same',np.where(fo>=0,'other','bg'));so=sent_of[lo:own0]
                for c in CONDS:
                    h=np.zeros(len(keys),bool)
                    for cl in ('same','other','bg'):
                        m=cls==cl;h[m]=hidden(c,cl,d[m])
                    e=R[c];e['h_same'].append(int((h&(cls=='same')).sum()));e['h_other'].append(int((h&(cls=='other')).sum()));e['h_bg'].append(int((h&(cls=='bg')).sum()))
                    ns=(cls=='same').sum();e['vis_same_share'].append(float((~h&(cls=='same')).sum()/ns) if ns else np.nan)
                    vs=~h&(cls=='same');vo=~h&(cls=='other');e['n_same'].append(len(np.unique(so[vs])));e['n_other'].append(len(np.unique(so[vo])))
                    e['near'].append(float(d[vs].min()) if vs.any() else np.nan)
    return R
seeds=list(range(211,219)) if DS=='fq' else list(range(231,239))
if DS=='fq':
    import fq_e2e as FE;FE.install()
AG={c:{k:[] for k in ('h_same','h_other','h_bg','vis_same_share','n_same','n_other','near')} for c in CONDS}
for s in seeds:
    R=run(s)
    for c in CONDS:
        for k in AG[c]:AG[c][k].append(R[c][k])
pr(f'Selective masks vs distance band: access of the fact-sentence rows ({"FictionalQA web-v2, worlds 211-218" if DS=="fq" else "BindBench U12, seeds 231-238"}; chunks 7..127 every 8; every 4th row of every fact sentence; keys = earlier tokens within the natural 8192-token window)')
pr('  per fact-sentence row: hidden keys (same-fact / other-fact / background tokens) | visible same-fact pair share | earlier same-fact sentences with a visible token | earlier other-fact sentences with a visible token | distance to the nearest VISIBLE same-fact token (median [p5, p95], share of rows with none)')
for c in CONDS:
    A={k:np.concatenate([np.asarray(x,float) for x in v]) for k,v in AG[c].items()};nr=A['near'];ok=np.isfinite(nr)
    nd=f'median {np.median(nr[ok]):.0f} [{np.percentile(nr[ok],5):.0f}, {np.percentile(nr[ok],95):.0f}]' if ok.any() else 'none visible'
    pr(f'  {c:6s} hidden same {A["h_same"].mean():7.1f} other {A["h_other"].mean():7.1f} bg {A["h_bg"].mean():7.1f} (total {A["h_same"].mean()+A["h_other"].mean()+A["h_bg"].mean():7.1f}) | vis same share {np.nanmean(A["vis_same_share"]):.3f} | same sents {A["n_same"].mean():5.2f} | other sents {A["n_other"].mean():6.1f} | nearest visible same {nd}, rows with none {1-ok.mean():.3f}')
pr('  NOTE: V2 / V3 keep other-fact (V2) and background (V2, V3) keys VISIBLE but in their CLEAN state (no fact-sentence information in them); V0 and the band keep natural states. The band masks EVERY row (background rows too) and the loss of every token comes from the banded forward; the selective masks change the fact rows only (the non-fact loss comes from the natural forward in loss F; no non-fact loss in loss S and ISO1). Counts are for the fact-sentence rows only.')
if OUT:open(OUT,'w').write('\n'.join(L)+'\n')
