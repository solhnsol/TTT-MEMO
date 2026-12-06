"""Original-paper multiple choice and answer NLL on saved FQ weights (part of job 1380 'fqgrid'; GPU; READ ONLY; NEW file; implementation thread 12/06; E59 [S0605-FQGRID-R4], Hans 12/06 09:34 KST "그러자"). Run through fq_e2e.py (run mode) so that the FQ world and items are installed.
Items: fq/worlds_web/mcq4_items.json (fq/code/fq_mcq4.py): per fact one MAIN 4-way question (the paper filter: blind_grade_avg <= 0.25, exact input dedup) + the EXTRA questions about the same answer.
Scoring = lm-eval multiple_choice (EleutherAI lm-evaluation-harness api/task.py + api/model.py _encode_pair): context = input.rstrip() ('Question: ...\\n\\nAnswer:'), continuation = '  ' + choice (the trailing space of input + target_delimiter ' '), continuation tokens = tok(context + continuation)[len(tok(context)):]; ll = summed log p of the continuation tokens; acc = argmax ll == target; acc_norm = argmax ll / len(choice in characters) == target. Two read conditions:
  plain  BOS + context + continuation, nothing before (= lm-eval with a BOS token; Packed.r0);
  sq8    the R1 framing: BOS + SQuAD 8192 tail, then the row slot + '\\n\\n' + context + continuation (Packed.r1, as every R1 read).
Answer NLL: -log p(' ' + gold | question) in both conditions (rows of the same kind, continuation ' ' + gold).
Weights: W0 and every ARM=PATTERN of --srcs (json of e59_grid / e59_cbo format: arms[ARM].reads['128'].final_state). Output fq_mcq_s<seed>.json: per weights and condition the raw ll of every choice row, acc / acc_norm per main item, answer NLL per fact.
  python3 fq_e2e.py run fq_mcq_read.py --seed 211 --out O --srcs 'V0F=O/grid_s{seed}.json,V2F=...,ISO1=O/cbo_s{seed}.json'"""
import sys,os,json,time,pathlib,argparse
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
MCQ=ROOT/'experiments/exp07_write_ladder/fq/worlds_web/mcq4_items.json'
INV={211+i:201+i for i in range(8)}
def rows_of(tok,bos,slot,ctx,cont):
    """(plain row, sq8 row) in Packed raw format (ids, (a, b)) with logp indices a..b-1 scoring the continuation tokens"""
    c=tok.encode(ctx,add_special_tokens=False).ids;wh=tok.encode(ctx+cont,add_special_tokens=False).ids;assert wh[:len(c)]==c and len(wh)>len(c),(ctx,cont)
    plain=([bos]+wh,(len(c),len(wh)))
    t='\n\n'+ctx;tc=tok.encode(t,add_special_tokens=False).ids;tw=tok.encode(t+cont,add_special_tokens=False).ids;assert tw[:len(tc)]==tc
    ids=list(slot)+tw;off=len(slot);sq=(ids,(off+len(tc)-1,off+len(tw)-1))
    return plain,sq
def build_rows(tok,bos,slot,items,facts):
    R=[];meta=[]
    for it in items:
        for q in [it['main']]+it['extra']:
            ctx=q['input'].rstrip();ws=q['input'][len(ctx):]
            for j,ch in enumerate(q['choices']):pl,sq=rows_of(tok,bos,slot,ctx,ws+' '+ch);R.append((pl,sq));meta.append(dict(kind='mc',fact=it['fact'],qid=q['qid'],main=q is it['main'],choice=j,target=q['target_idx'],nchar=len(ch)))
    for f in facts:
        pl,sq=rows_of(tok,bos,slot,f['X'],' '+f['P']);R.append((pl,sq));meta.append(dict(kind='nll',fact=f['id']))
    return R,meta
def summarize(ll,meta):
    ll=np.asarray(ll);out=dict(acc=[],acc_norm=[],acc_all=[],acc_norm_all=[],nll={})
    groups={}
    for i,m in enumerate(meta):
        if m['kind']=='mc':groups.setdefault((m['fact'],m['qid']),[]).append(i)
        else:out['nll'][str(m['fact'])]=float(-ll[i])
    for (f,q),ix in groups.items():
        m0=meta[ix[0]];l=ll[ix];n=np.asarray([meta[i]['nchar'] for i in ix],float);a=float(np.argmax(l)==m0['target']);an=float(np.argmax(l/n)==m0['target'])
        out['acc_all'].append(a);out['acc_norm_all'].append(an)
        if m0['main']:out['acc'].append(a);out['acc_norm'].append(an)
    return {k:(float(np.mean(v)) if isinstance(v,list) else v) for k,v in out.items()}|dict(n_main=len(out['acc']),n_all=len(out['acc_all']))
def state_path(f):
    """pod-safe: absolute path if it exists, else the part after 'TTT-MEMO/' under ROOT, else relative to ROOT"""
    if os.path.isabs(f) and os.path.exists(f):return f
    if 'TTT-MEMO/' in f:return str(ROOT/f.split('TTT-MEMO/',1)[1])
    return str(ROOT/f)
def run(a):
    import jax,e55_run as R55,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,stage2
    NM.register_engine();QR.K0=0;NM.K0=0;lg=lambda *x:print(*x,flush=True);seed=a.seed;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    LD,s3,C=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    enc,w,tf=R55.build(type('A',(),dict(seed=seed))(),seed);tok=rt.tok;slot=stage2.make_slot(tok,None)
    items=json.load(open(a.mcq))['worlds'][str(INV[seed])];assert [it['fact'] for it in items]==list(range(16))
    R,meta=build_rows(tok,rt.bos,slot,items,w['facts']);tail=R55.out_tail_8192(LD,tok,rt.bos,R55.forbid_list(w))
    with rt32.mesh,jax.default_matmul_precision('highest'):
        T_=LD._TailCtx(rt32,list(tail));Ppl=LD.packing.Packed(T_,[r[0] for r in R],GP=2);Psq=LD.packing.Packed(T_,[r[1] for r in R],GP=2)
    def score(m):
        m32=rd.to_fp32(m)
        with jax.default_matmul_precision('highest'):pl=np.asarray(Ppl.r0(m32));sq=np.asarray(Psq.r1(m32))
        del m32;return dict(plain=pl.tolist(),sq8=sq.tolist())
    RES=dict(seed=seed,meta=meta,mcq_file=str(a.mcq),scoring='lm-eval multiple_choice (acc = sum logprob, acc_norm = sum logprob / choice characters); plain = BOS + context + continuation (Packed.r0), sq8 = R1 framing (Packed.r1)',weights={},summary={},args=vars(a))
    t0=time.monotonic();S=score(rt.base);RES['weights']['W0']=S;RES['summary']['W0']={c:summarize(S[c],meta) for c in S};lg(f'seed {seed} W0: {RES["summary"]["W0"]} ({time.monotonic()-t0:.0f}s, {len(R)} rows)')
    SRC={x.split('=',1)[0]:x.split('=',1)[1] for x in a.srcs.split(',') if x}
    for arm,pat in SRC.items():
        sj=json.load(open(pat.format(seed=seed)));fs=sj['arms'][arm]['reads'][str(a.expo)]['final_state'];fn=state_path(fs['_file'])
        m=rd.load_state(fn,fs['_hash']);t0=time.monotonic();S=score(m);RES['weights'][arm]=S;RES['summary'][arm]={c:summarize(S[c],meta) for c in S};del m
        lg(f'seed {seed} {arm}: {RES["summary"][arm]} ({time.monotonic()-t0:.0f}s)');json.dump(RES,open(out/f'fq_mcq_s{seed}.json','w'))
    json.dump(RES,open(out/f'fq_mcq_s{seed}.json','w'));lg('wrote',out/f'fq_mcq_s{seed}.json')
def selftest():
    sys.path.insert(0,str(HERE));import fq_world as FW,stage2
    tok=FW.load_tokenizer();slot=stage2.make_slot(tok,None);items=json.load(open(MCQ))
    for b in range(201,209):
        import fq_e2e as FE;w=FE.to_gen_world_web(FW.load_world(ROOT/f'experiments/exp07_write_ladder/fq/worlds_web/e2e/fq_{b}_cap3_VAR_w0.json'),tok);its=items['worlds'][str(b)]
        R,meta=build_rows(tok,128000,slot,its,w['facts'])
        for (pl,sq),m in zip(R,meta):
            for ids,(a_,b_) in (pl,sq):assert 0<a_<b_<=len(ids)-1+1 and b_<=len(ids)
            if m['kind']=='mc':
                q=[x for it in its for x in [it['main']]+it['extra'] if x['qid']==m['qid']][0];ch=q['choices'][m['choice']]
                assert tok.decode(pl[0][pl[1][0]+1:pl[1][1]+1]).strip()==ch.strip() and tok.decode(sq[0][sq[1][0]+1:sq[1][1]+1]).strip()==ch.strip(),(b,ch)
        s=summarize(np.random.default_rng(0).normal(size=len(meta)),meta);assert s['n_main']==16
    print('fq_mcq_read selftest ok: rows of 8 worlds, continuation tokens decode to the choice in both framings')
if __name__=='__main__':
    ap_=argparse.ArgumentParser();ap_.add_argument('--seed',type=int,default=211);ap_.add_argument('--out');ap_.add_argument('--srcs',default='');ap_.add_argument('--expo',type=int,default=128);ap_.add_argument('--mcq',default=str(MCQ));ap_.add_argument('--selftest',action='store_true');a=ap_.parse_args()
    selftest() if a.selftest else run(a)
