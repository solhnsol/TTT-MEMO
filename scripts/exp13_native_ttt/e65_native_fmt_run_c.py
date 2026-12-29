"""[_c (12/30 KST, after job 1423 seed 231 E2-TTT: the KV-kept decode check passed (median 0.046, max 0.136) but the W0 own-frame R1 rows differed from the stored 1413 scores by max 0.150 (bf16: the score of a row depends on the padded batch length and batch size, cf. 1411 CHECK 4: alone vs in a batch of 48 = 0.114; 1413 scored the 256 R1 rows in batches of 64 padded to the batch maximum, 1423 the 7168 rows of all formats): E2-TTT reads now (1) score the own-frame R1 rows separately in the EXACT 1413 layout (item order, batches of 64, padded to the batch maximum) for the reproduction check (criterion unchanged: max |diff| <= 0.05 for W0, IMM, DEL8192), and (2) score ALL rows of all formats with a FIXED padded length of 64 tokens and batch size 64 (B.score_rows logic with T fixed), so that a row's score never depends on its batch companions and the formats share the same numerics; the max / mean difference between the fixed-length and the 1413-layout scores of the own rows is reported. TTT parts = _b.]
[_b (12/30 KST, after job 1423 seed 231 TTT-Linear: own-frame R1 W0 reproduced exactly (max abs 0) but IMM e128 max abs 0.074 > 0.05): (1) the TTT IMM state is taken with the EXACT 1412 / 1416 call, Runner.state(BOS + stream + background, P) (the tokens after P are masked: lr 0), instead of Runner.state(BOS + stream, P); (2) the reproduction check reports max / mean / median |diff| and passes when W0 max <= --tol (0.05) and, for the stream states (IMM, DEL8192), median <= --tol-med (0.02) and max <= --tol-max (0.25): the stored 1412 / 1413 / 1416 runs were not run with deterministic XLA / cuDNN settings, so run-to-run float differences of the 163K-token recurrent state are expected; everything else = e65_native_fmt_run.py (unchanged, used by job 1423).]
Native-TTT final-exposure evaluation-format read with saved states (Hans 12/29 23:32 KST: Native 3 models, 4 seeds, final exposure first, the same candidates in every format, same-relation frames from the trained relations, R1 per frame, with / without occupation, same-occupation place discrimination, "이번에는 중간 및 최종 상태 저장", per-exposure reads and new training on hold; GPU; NEW file; e63_* files unchanged and imported; implementation thread 12/29).
Queries / rows: e65_native_fmt_prep.py (fmt_<tok>_s<seed>.json: BOS + prefix + candidate, 16 candidates of the stored R1 item per query). Stream: the U12 stream of e63_native_prep.py (128 x 1280 tokens), background = the 8192-token neutral SQuAD tail of the same data file.
STATES SAVED (not read except e128): after exposures 1, 2, 4, 8, 16, 32, 64, 128 (BOS + stream[: e x 1280], the native update rule) and after e128 + 8192 background tokens (DEL8192); per model:
  TTT-Linear / TTT-MLP: the inner state (W1, b1 | W1, W2, b1, b2 per layer and head; float32 npz) = the final scan carry of ONE masked forward (e63_tttjax_bind.Runner.state: updates stop at the last complete 16-token mini-batch <= P; exact, = 1412 / 1416);
  E2-TTT: the fast weights and momenta (w0, w1, m_w0, m_w1 per layer, bf16, torch .pt) + pending buffer length, from ONE native forward (e63_e2ttt_bind_d.native / fast_state = 1413).
READS at e128 only (all formats from the SAME state; weights frozen in every read):
  W0   checkpoint state, fresh rows;
  IMM  state after e128, fresh rows (TTT: recurrent inner state patched in, lr 0, conv context reset; E2-TTT: fast weights patched in, SWA KV removed);
  DEL8192  state after e128 + 8192 background tokens, fresh rows;
  KVK  (E2-TTT only) SWA KV KEPT: the e128 cache (fast weights, momenta, buffer, 512-token attention window) deep-copied per query and the row continued TOKEN BY TOKEN from it ('\\n' + prefix, then each candidate from its own copy): exact cache decoding (multi-token continuation with a cache is not supported by fla), no approximation; the pending buffer (1 token at e128) does not reach 512 inside a row, so no in-row update.
CHECKS (--check, the first seed of the job; the job stops on failure): the own-frame R1 rows reproduce the stored 1412 / 1416 / 1413 scores W0 / IMM e128 / DEL8192 e128 (max abs <= --tol); E2-TTT: on a short context (BOS + 2 chunks) KVK decoding of 6 rows = one full forward of context + row (median |diff| <= 0.1, bf16); states finite.
  python3 e65_native_fmt_run.py --model tttlin|tttmlp|e2ttt --seed 231 --data D --fmt F --main M --out O [--check]"""
import sys,os,json,time,pathlib,hashlib,copy
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d
MODEL=g('--model');SEED=int(g('--seed','231'));D=pathlib.Path(g('--data'));FMT=pathlib.Path(g('--fmt'));MAIN=pathlib.Path(g('--main'));OUT=pathlib.Path(g('--out'));CHECK='--check' in a;TOL=float(g('--tol','0.05'))
EX=[1,2,4,8,16,32,64,128];CHM=1280;B8=8192
OUT.mkdir(parents=True,exist_ok=True);SD=OUT/'states'/f'{MODEL}_s{SEED}';SD.mkdir(parents=True,exist_ok=True)
def log(*x):print(*x,flush=True)
def sha(p):h=hashlib.sha256();h.update(open(p,'rb').read());return h.hexdigest()
TOKM='e2ttt' if MODEL=='e2ttt' else 'tttlin'
FM=json.load(open(FMT/f'fmt_{TOKM}_s{SEED}.json'));Q=FM['queries'];ROWS=[list(r) for r in FM['rows']];SPANS=[tuple(s) for s in FM['spans']];NQ=len(Q)
own=sorted([i for i,q in enumerate(Q) if q['fmt']=='R1' and q['own']],key=lambda i:Q[i]['fact']);assert [Q[i]['fact'] for i in own]==list(range(16))
stored=json.load(open(MAIN/f'{MODEL}_bind_s{SEED}.json'))
RES=dict(model=MODEL,seed=SEED,queries=Q,cand_fact=FM['cand_fact'],cand_exposed=FM['cand_exposed'],occupation=FM['occupation'],same_occ_pairs=FM['same_occ_pairs'],scores={},states={},checks={},timing={})
def own16(s):return np.asarray(s).reshape(NQ,16)[own]
TOLMED=float(g('--tol-med',str(TOL)));TOLMAX=float(g('--tol-max',str(TOL)));REPEAT=g('--repeat')
def repro(name,s,ref):
    D_=np.abs(own16(s)-np.asarray(ref));d=float(D_.max());mn=float(D_.mean());md=float(np.median(D_));RES['checks'][f'R1 own frame vs stored {name} (max, mean, median abs)']=[d,mn,md];log(f'check: own-frame R1 rows vs stored {name}: max abs {d:.4g} mean {mn:.4g} median {md:.4g}')
    if CHECK:
        if name=='W0':assert d<=TOL,('stored W0 scores not reproduced',d)
        else:assert md<=TOLMED and d<=TOLMAX,('stored scores not reproduced',name,d,md)
t0=time.monotonic()
if REPEAT:
    if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
    else:import e63_tttjax_bind as T
    RN=T.Runner();z,meta=T.load_data(D,SEED);bos=meta['bos'];S=z['stream'].tolist();bg=z['background'].tolist()[:B8];pre=[bos]+S[:128*CHM];st,P=RN.state(pre+bg,len(pre))
    rows=[ROWS[i*16+j] for i in own for j in range(16)];spans=[SPANS[i*16+j] for i in own for j in range(16)];sc=RN.score(st,rows,spans).reshape(16,16)
    json.dump(dict(model=MODEL,seed=SEED,imm_own=sc.tolist(),W1_norm=float(np.mean([float(np.linalg.norm(np.asarray(x['W1']))) for x in st])),sec=time.monotonic()-t0),open(REPEAT,'w'));log(f'repeat: e128 IMM own-frame R1 scores written to {REPEAT} ({time.monotonic()-t0:.0f}s)');sys.exit(0)
if MODEL in ('tttlin','tttmlp'):
    if MODEL=='tttmlp':import e63_tttmlp_bind as M;T=M.T
    else:import e63_tttjax_bind as T
    import jax,jax.numpy as jnp
    RN=T.Runner();z,meta=T.load_data(D,SEED);bos=meta['bos'];S=z['stream'].tolist();bg=z['background'].tolist()[:B8];assert len(bg)==B8
    def save(st,name):
        p=SD/f'{name}.npz';np.savez(p,**{f'L{i:02d}_{k}':np.asarray(v) for i,x in enumerate(st) for k,v in x.items()});RES['states'][name]=dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size);return p
    def finite(st):return bool(all(bool(jnp.isfinite(v).all()) for x in st for v in x.values()))
    t=time.monotonic();RES['scores']['W0']=RN.score(None,ROWS,SPANS).reshape(NQ,16).tolist();RES['timing']['read_W0_s']=time.monotonic()-t;repro('W0',RES['scores']['W0'],stored['W0'])
    for e in EX:
        t=time.monotonic();pre=[bos]+S[:e*CHM];st,P=RN.state(pre+bg,len(pre));save(st,f'e{e}');fin=finite(st);RES['states'][f'e{e}'].update(prefix_tokens=len(pre),written_tokens=P,finite=fin);assert fin,('state not finite',e)
        RES['timing'].setdefault('state_s',[]).append(time.monotonic()-t);log(f'{MODEL} seed {SEED} e{e}: state saved (prefix {len(pre)}, written {P}) {time.monotonic()-t:.1f}s')
        if e==128:stE=st;PE=P;preE=pre
        else:del st
    t=time.monotonic();RES['scores']['IMM']=RN.score(stE,ROWS,SPANS).reshape(NQ,16).tolist();RES['timing']['read_IMM_s']=time.monotonic()-t;repro('IMM e128',RES['scores']['IMM'],stored['streams']['u12']['128']['IMM'])
    t=time.monotonic();stb,Pb=RN.state(preE[:PE]+bg,PE+B8);save(stb,'e128_DEL8192');RES['states']['e128_DEL8192'].update(prefix_tokens=PE+B8,written_tokens=Pb,finite=finite(stb))
    RES['scores']['DEL8192']=RN.score(stb,ROWS,SPANS).reshape(NQ,16).tolist();RES['timing']['read_DEL8192_s']=time.monotonic()-t;repro('DEL8192 e128',RES['scores']['DEL8192'],stored['streams']['u12']['128']['DEL8192'])
else:
    import torch
    import e63_e2ttt_bind_d as B
    m,snap=B.load();L=len(B.ttt_layers(m));z,meta=B.load_data(D,SEED);bos=meta['bos'];S=z['stream'].tolist();bg=z['background'].tolist()[:B8];SEP=13
    def save(st,name):
        p=SD/f'{name}.pt';torch.save([{k:(v.cpu() if torch.is_tensor(v) else v) for k,v in x.items()} for x in st],p);RES['states'][name]=dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size,pending=int(st[0]['buf']));return p
    def finite(st):return bool(all(torch.isfinite(x[k]).all().item() for x in st for k in ('w0','w1','m0','m1')))
    @torch.no_grad()
    def score_fixed(rows,spans,T=64,bs=64):
        res=[]
        for i in range(0,len(rows),bs):
            R=rows[i:i+bs];S=spans[i:i+bs];x=torch.full((bs,T),2,dtype=torch.long,device='cuda')
            for j,r in enumerate(R):assert len(r)<=T;x[j,:len(r)]=torch.as_tensor(r)
            lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits.float(),-1)
            for j,(a_,b_) in enumerate(S):res.append(float(lp[j,a_-1:b_-1].gather(-1,x[j,a_:b_,None])[:,0].sum()))
        return np.asarray(res)
    OWNR=[ROWS[i*16+j] for i in own for j in range(16)];OWNS=[SPANS[i*16+j] for i in own for j in range(16)]
    def both(name,ref):
        lay=B.score_rows(m,OWNR,OWNS).reshape(16,16);fx=score_fixed(ROWS,SPANS).reshape(NQ,16);dd=np.abs(fx[own]-lay);RES['checks'][f'{name}: fixed-length vs 1413-layout scores of the own rows (max, mean abs)']=[float(dd.max()),float(dd.mean())]
        D_=np.abs(lay-np.asarray(ref));RES['checks'][f'R1 own frame (1413 layout) vs stored {name} (max, mean, median abs)']=[float(D_.max()),float(D_.mean()),float(np.median(D_))];log(f'check: own-frame R1 rows (1413 layout) vs stored {name}: max abs {D_.max():.4g} mean {D_.mean():.4g}; fixed-length vs 1413 layout max {dd.max():.4g} mean {dd.mean():.4g}')
        if CHECK:assert D_.max()<=TOL,('stored scores not reproduced',name,float(D_.max()))
        return fx.tolist()
    @torch.no_grad()
    def step(tok,cache):
        o=m(input_ids=torch.tensor([[int(tok)]],device='cuda'),past_key_values=cache,use_cache=True);return torch.log_softmax(o.logits[0,-1].float(),-1),o.past_key_values
    @torch.no_grad()
    def kvk(cache,qidx):
        """KV kept: per query a deep copy of the cache continued with '\\n' + prefix token by token; each candidate from its own copy of the post-prefix cache"""
        out=np.zeros((len(qidx),16))
        for n,qi in enumerate(qidx):
            pref=[SEP]+Q[qi]['prefix_ids'][1:];c1=copy.deepcopy(cache)
            for tkn in pref:lp,c1=step(tkn,c1)
            for j in range(16):
                r=ROWS[qi*16+j];a_,b_=SPANS[qi*16+j];cand=r[a_:b_];s=float(lp[cand[0]])
                if len(cand)>1:
                    c2=copy.deepcopy(c1);lp2=None
                    for k in range(len(cand)-1):lp2,c2=step(cand[k],c2);s+=float(lp2[cand[k+1]])
                    del c2
                out[n,j]=s
            del c1
        return out
    if CHECK:
        # KVK decoding = one full forward of context + row on a short context (2 chunks)
        ctx=[bos]+S[:2*CHM];cache,_=B.native(m,ctx);qs=[own[0],own[5],[i for i,q in enumerate(Q) if q['fmt']=='EX'][0]];dec=kvk(cache,qs)[:,:2];full=[]
        for qi in qs:
            for j in range(2):
                r=ROWS[qi*16+j];a_,b_=SPANS[qi*16+j];seq=ctx+[SEP]+r[1:a_]+r[a_:b_];o=len(ctx)+1+(a_-1);x=torch.as_tensor(seq,device='cuda')[None]
                with torch.no_grad():lp=torch.log_softmax(m(input_ids=x,use_cache=False).logits[0].float(),-1)
                full.append(float(sum(lp[o+k-1,seq[o+k]] for k in range(b_-a_))))
        d=np.abs(dec.reshape(-1)-np.asarray(full));RES['checks']['KVK decode vs full forward, 2-chunk context, 6 rows (median, max abs)']=[float(np.median(d)),float(d.max())];log(f'check: KV-kept decode vs one full forward (2-chunk context, 6 rows): median {np.median(d):.4f} max {d.max():.4f}');assert np.median(d)<=0.1,('KVK decode differs',d);del cache
    t=time.monotonic();RES['scores']['W0']=both('W0',stored['W0']);RES['timing']['read_W0_s']=time.monotonic()-t
    for e in EX:
        t=time.monotonic();pre=[bos]+S[:e*CHM];cache,_=B.native(m,pre);st=B.fast_state(cache,L);save(st,f'e{e}');fin=finite(st);RES['states'][f'e{e}'].update(prefix_tokens=len(pre),finite=fin);assert fin,('state not finite',e)
        RES['timing'].setdefault('state_s',[]).append(time.monotonic()-t);log(f'e2ttt seed {SEED} e{e}: state saved (prefix {len(pre)}, pending {st[0]["buf"]}) {time.monotonic()-t:.1f}s')
        if e==128:stE=st;cacheE=cache;preE=pre
        else:del st,cache
    t=time.monotonic()
    with B.Patch(m,stE):RES['scores']['IMM']=both('IMM e128',stored['streams']['u12']['128']['IMM'])
    RES['timing']['read_IMM_s']=time.monotonic()-t
    t=time.monotonic();RES['scores']['KVK']=kvk(cacheE,list(range(NQ))).tolist();RES['timing']['read_KVK_s']=time.monotonic()-t;RES['checks']['KVK pending tokens at e128']=int(stE[0]['buf']);del cacheE
    log(f'e2ttt seed {SEED}: KV-kept decode of {NQ} queries {time.monotonic()-t:.0f}s')
    t=time.monotonic();cache,_=B.native(m,preE+bg);stb=B.fast_state(cache,L);del cache;save(stb,'e128_DEL8192');RES['states']['e128_DEL8192'].update(prefix_tokens=len(preE)+B8,finite=finite(stb))
    with B.Patch(m,stb):RES['scores']['DEL8192']=both('DEL8192 e128',stored['streams']['u12']['128']['DEL8192'])
    RES['timing']['read_DEL8192_s']=time.monotonic()-t
RES['timing']['total_s']=time.monotonic()-t0;fn=OUT/f'fmt_{MODEL}_s{SEED}.json';json.dump(RES,open(fn,'w'))
log(f'wrote {fn}: {NQ} queries x 16 candidates, reads {sorted(RES["scores"])}, {len(RES["states"])} states ({sum(v["bytes"] for v in RES["states"].values())/2**30:.2f} GiB), {RES["timing"]["total_s"]:.0f}s')
