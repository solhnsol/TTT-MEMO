"""FictionalQA web-background worlds on TTT-E2E 3B: the U12 grid / ISO1 code run UNCHANGED on the FQ worlds (job 1380 'fqgrid'; GPU; NEW file, no existing file is edited; implementation thread 12/06; E59 [S0605-FQGRID] + R1..R4, Hans 12/06 09:42 KST "응 FQA 만 우선 돌려보자"; EXPLORATORY: worlds and the main metric are fixed before the results, every run is reported).
World: experiments/exp07_write_ladder/fq/worlds_web/e2e/fq_<b>_cap3_VAR_w0.json (labels 211..218 = builder seeds 201..208; 16 facts, every fact exactly once per chunk, 128 chunks of exactly 1024 Llama-3 tokens, background = Dolma v1.6 sample c4 web sentences; fq/code/fq_web_worlds.py). What this wrapper patches in this process only:
  - e55_run.build -> (Llama-3 enc, fq_world.to_gen_world(world), tokenizer file); e59_u12.install / e57_oracle_run.register_cell -> no U12 cell (read points of the cell are not used by the grid / ISO1 code);
  - read items (e59_kvpos2.items2 and gen_facts.fresh_places): 16 items, prefix = the dataset question ('Question: ...\\n\\nAnswer:'), candidates = own gold (gold_idx 0) + 11 other world golds (seeded per fact as items2: random.Random('kvpos2|<label>|<fact>')) + the 4 NEVER-exposed control golds (world 'ctrl': reserve / control facts, events excluded from the stream) = 12 exposed + 4 never exposed, all ' '+gold of 3 Llama-3 tokens;
  - e59_leak_probe.answer_positions -> the answer token positions of the world file (answer_pos, fq_web_worlds.py); place = answer tokens (3 for 81 % of the sentences); the U12 place-token diagnostics of the grid (2-token places) are therefore empty for FQ;
  - e59_grid: loaded from its source with ONE textual change (the 'every fact exactly once per chunk' assert uses the world's fact count instead of 32); X2F (form only, prepared, Hans decides): the altered stream is the X2a file of fq_x2a.py instead of e59_forminfo X2.
Cells: V0F (= NAT), V2F, V3F (e59_grid), ISO1 (e59_cbo, one isolated packed step per chunk). Reads R1 (BOS + SQuAD 8192, 16 x 16) at 8/16/32/64/96/128, final weights saved.
Modes:
  python3 fq_e2e.py grid --seed 211 --out O --cells V0F,V2F,V3F --nch 128 --expo 8,16,32,64,96,128 --save-final      (all e59_grid.py options)
  python3 fq_e2e.py cbo  --seed 211 --out O --arms ISO1 --nch 128 --expo 8,16,32,64,96,128 --save-final           (all e59_cbo.py options)
  python3 fq_e2e.py run e59_intro.py --seed 211 --arm NAT --out O        (any read script built on the U12 setup: e59_intro, e59_cleanread, e59_nametest, e59_geneval, fq_mcq_read; e59_intro's stream-like background = the WEB8 text)
  python3 fq_e2e.py w0   --out O [--labels 211,...]      W0 R1 (pod check): per fact margin gold - best wrong for (a) the 16 world golds (the old screen rule: margin > 0 = would be screened out) and (b) the run items (12 exposed); flags the facts that were never screened on E2E (not in the old E2E worlds worlds_w0c)
  python3 fq_e2e.py selftest      CPU: world / items / rows / stream / masks on the FQ worlds (no model)
Env FQ_WORLDS overrides the world directory."""
import sys,os,json,time,pathlib,random,runpy
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
NREAD=16;NEXP=12;NCTRL=4;CH=1024
WDIR=pathlib.Path(os.environ.get('FQ_WORLDS',str(ROOT/'experiments/exp07_write_ladder/fq/worlds_web/e2e')))
OLD_E2E=ROOT/'experiments/exp07_write_ladder/fq/worlds_w0c'
INV={211+i:201+i for i in range(8)}
STATE={}
def world_file(label):return WDIR/f'fq_{INV[int(label)]}_cap3_VAR_w0.json'
def to_gen_world_web(w,tk,read_apps=None):
    """fq_world.to_gen_world for the web-v2 worlds: the chunk ids / fact-sentence spans are the STORED ones (chunk_ids / chunk_sents, parts tokenised one by one + separator), never re-tokenised; facts / controls / items exactly as fq_world"""
    import fq_world as FW
    assert str(w.get('format','')).startswith('web-v2'),'not a web-v2 world'
    def fit(world,t,tok_):
        ids=list(world['chunk_ids'][t]);sents=[dict(fact=x['fact'],frame=x['anchor'],app=t,start=x['start'],end=x['end'],text=world['facts'][x['fact']]['anchors'][x['anchor']]['text']) for x in world['chunk_sents'][t]]
        return ids,sents,dict(chunk=t,n0=len(ids),action='none',n1=len(ids))
    orig=FW.fit_chunk;FW.fit_chunk=fit
    try:gw=FW.to_gen_world(w,tk,**({'read_apps':read_apps} if read_apps else {}))
    finally:FW.fit_chunk=orig
    assert list(gw['sep'])==list(w['sep']) and all(len(c['ids'])==CH for c in gw['chunks']);return gw
def fq_items2(world,UX):
    """FQ read items in the e59_kvpos2.items2 format: own gold + 11 other golds (seeded as items2) + the never-exposed control golds UX"""
    facts=[f for f in world['facts'] if f['id']<NREAD];assert len(facts)==NREAD and len(UX)==NCTRL;items=[]
    for f in facts:
        r=random.Random(f"kvpos2|{world['seed']}|{f['id']}");oth=[g for g in facts if g['id']!=f['id']];r.shuffle(oth);cl=[f]+oth[:NEXP-1]
        items.append({'kind':'fact','fact':f['id'],'group':f['group'],'name_id':f['id'],'place_id':f['id'],'name':f['qid'],'qframe':0,'prefix':f['X'],'cands':[' '+x['P'] for x in cl]+[' '+u for u in UX],'gold_idx':0,'cand_fact':[x['id'] for x in cl]+[-1]*len(UX),'cand_group':[x['group'] for x in cl]+[-1]*len(UX),'cand_same':[x['group']==f['group'] for x in cl]+[False]*len(UX),'cand_exposed':[True]*NEXP+[False]*len(UX),'n_rank':NEXP})
    return items
def fq_answer_positions(w,tk,nch):
    """e59_leak_probe.answer_positions format from the world's answer_pos: place = answer tokens, name = [], order 'name_first' (the question names the fact, the answer comes after)"""
    out=[]
    for k in range(nch):
        ap=STATE['answer_pos'][k];sp={int(x['fact']):(int(x['start']),int(x['end'])) for x in w['chunks'][k]['sents']};row=[]
        for f,pp in sorted(ap.items(),key=lambda t:int(t[0])):
            pp=list(pp or []);row.append(dict(fact=int(f),span=sp[int(f)],place=pp,name=[],order='name_first',second=pp,first=[]))
        out.append(row)
    return out,0,sum(len(r) for r in out)
def install(wdir=None):
    global WDIR
    if wdir:WDIR=pathlib.Path(wdir)
    import gen_facts as G,e55_run as R55,e57_oracle_run as OR,e59_u12 as U,e59_kvpos2 as KP,e59_leak_probe as LP,fq_world as FW
    tf=str(ROOT/'data/tokenizer/llama3/tokenizer.json');tk=FW.load_tokenizer(tf)
    U.install=lambda:G;OR.register_cell=lambda cell:dict(read_apps=(8,16,32,64,96,128))
    def build(a,seed=None,read_apps=None,arms=None):
        seed=int(a.seed if seed is None else seed);w=FW.load_world(world_file(seed));gw=to_gen_world_web(w,tk,tuple(sorted(read_apps)) if read_apps else None);assert gw['seed']==seed
        STATE.update(gw=gw,world=w,answer_pos=w['answer_pos'],world_file=str(world_file(seed)),world_sha=w['sha']);return G.load_enc(tf),gw,tf
    R55.build=build
    def fresh(w,enc,n=16):
        u=[c['P'] for c in w['ctrl']];assert n==NCTRL and len(u)==NCTRL,(n,len(u));return u
    G.fresh_places=fresh;KP.items2=fq_items2;LP.answer_positions=fq_answer_positions
    import e59_forminfo as FI
    _fi=FI.build
    def fi_build(world,ids,tk_,kind,enc=None):
        if kind!='X2':return _fi(world,ids,tk_,kind,enc)
        b=INV[int(world['seed'])];alt=np.load(WDIR.parent/'x2a'/'e2e'/f'fq_{b}_x2a.npy').astype(np.int64).reshape(-1)[:len(ids)];assert alt.shape==np.asarray(ids).shape
        return alt,dict(kind='X2a',changed_tokens=int((alt!=np.asarray(ids)).sum()),sentences=int(sum(len(a) for a in STATE['answer_pos'])),source='fq_x2a.py')
    FI.build=fi_build
    W8=json.load(open(WDIR.parent/'web8_e2e.json'))['ids'];assert len(W8)==8*CH      # e59_intro 'stream-like background' (ctxS / bgS) = 8 chunks of web text never used in writing (fq_web_worlds.web8)
    G.default_bg_pool=lambda *a_,**k_:['',''];G.reference_grams=lambda *a_,**k_:None;G.cell_books=lambda *a_,**k_:None;G.make_units=lambda *a_,**k_:[]
    G.bg_stream=lambda n,enc,units,seed,sep:[dict(ids=list(W8[i*CH:(i+1)*CH])) for i in range(n)]
    return G
def load_grid():
    """e59_grid source with the fact-count assert generalised; returns the path of the patched copy"""
    src=open(HERE/'e59_grid.py').read();old="==list(range(32)),'every fact exactly once per chunk'";assert src.count(old)==1,'e59_grid.py changed: the patch point is gone'
    src=src.replace(old,"==list(range(len(w['facts']))),'every fact exactly once per chunk'")
    return src
# Hans 12/06 11:37 KST "1 2 4 고고" (time cuts): (1) the intro background is the WEB8 text only (no SQuAD TTT; the saved after-TTT weights NATbg / NATbg0 / ISO1bg are after the web TTT), (2) W0 reads only where a baseline is needed (R1 and the collision read; plus the cheap W0 web-context read of the intro and the W0 MCQ), (4) clean rereads only V2F / V3F (job file). Textual patches applied when the read scripts are loaded (the files on disk are unchanged; every patch must match exactly once).
PATCHES={
 'e59_intro.py':[
  ("t0=time.monotonic();m2,log=T['ttt'](m,T['tail'],NW,0);RES['ttt']['W0|bg']=log;RES['W0']['bg']=r1(P,m2).tolist();del m2","t0=time.monotonic()"),
  ("RES['W0']['ctxS']=r1(PS_,m).tolist();m2,log=T['ttt'](m,T['bgt'],NW,0);RES['ttt']['W0|bgS']=log;RES['W0']['bgS']=r1(PS_,m2).tolist();del m2","RES['W0']['ctxS']=r1(PS_,m).tolist()"),
  ("""lg(f'  intro W0: bg / bgS TTT and reads {time.monotonic()-t0:.0f}s; W0 bg-TTT CE {[round(x["ce"],3) for x in RES["ttt"]["W0|bg"]]}')""","""lg(f'  intro W0: web-context read only {time.monotonic()-t0:.0f}s')"""),
  ("m2=run(T['tail'],nat,'bg');rd_['bg']=r1(P,m2).tolist()","rd_['ctxS']=r1(T['PS'],m).tolist();m2=run(T['bgt'],nat,'bg');rd_['bg']=r1(T['PS'],m2).tolist()"),
  ("'dS1':(np.asarray(rd_['bg'])-T['W0S']).tolist()","'dS1':(np.asarray(rd_['bg'])-np.asarray(RES['W0']['ctxS'])).tolist()"),
  ("m2=run(T['tail'],False,'bg0');rd_['bg0']=r1(P,m2).tolist()","m2=run(T['bgt'],False,'bg0');rd_['bg0']=r1(T['PS'],m2).tolist()"),
  ("'dS1':(np.asarray(rd_['bg0'])-T['W0S']).tolist()","'dS1':(np.asarray(rd_['bg0'])-np.asarray(RES['W0']['ctxS'])).tolist()"),
  ("PS_=T['PS'];rd_['ctxS']=r1(PS_,m).tolist();m2=run(T['bgt'],nat,'bgS');rd_['bgS']=r1(PS_,m2).tolist();del m2","pass"),
  ("if nat:m2=run(T['bgt'],False,'bgS0');rd_['bgS0']=r1(PS_,m2).tolist();del m2","pass")],
 'e59_cleanread.py':[("W0=score_all(rt.base,None),","W0=None,")],
 'e59_nametest.py':[("RES['pair']['W0']=pair_all(W0_32,None)","RES['pair']['W0']=None")],
 'e59_geneval.py':[("W0=evaluate(rt.base),arms={}","W0=None,arms={}"),("lg(f'seed {seed} W0:',{h:RES['W0'][h]['rates'] for h in RES['W0']})","lg(f'seed {seed} W0: not read (time cut 12/06)')")],
}
def patched_source(name):
    src=open(HERE/name).read()
    for old,new in PATCHES.get(name,[]):
        assert src.count(old)==1,(name,'patch point missing or not unique',old[:80]);src=src.replace(old,new)
    return src
def run_grid(argv):
    src=load_grid();sys.argv=[str(HERE/'e59_grid.py')]+argv;g={'__name__':'__main__','__file__':str(HERE/'e59_grid.py')};exec(compile(src,str(HERE/'e59_grid.py'),'exec'),g)
def run_cbo(argv):
    sys.argv=[str(HERE/'e59_cbo.py')]+argv;runpy.run_path(str(HERE/'e59_cbo.py'),run_name='__main__')
def w0(argv):
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--out');ap.add_argument('--labels',default=','.join(str(x) for x in range(211,219)));a=ap.parse_args(argv)
    import jax,e55_run as R55,e55_read as R,e55_gpu as RG,e57_natmask_run as NM,e57_qband_run as QR,gen_facts as G,fq_world as FW
    NM.register_engine();QR.K0=0;NM.K0=0;LD,s3,C=R55.lab();rt=LD.Runtime();rt32=LD.runtime_fp32();rd=RG.Reader55(rt,rt32,LD.packing,LD._TailCtx,LD.reuse.get_filter_spec,LD.reuse._hash_pytree,LD.jax,LD.eqx,LD.jnp)
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);ALL={}
    for lab in [int(x) for x in a.labels.split(',')]:
        t0=time.monotonic();enc,w,tf=R55.build(type('A',(),dict(seed=lab))(),lab);UX=G.fresh_places(w,enc,4)
        sets={'world16':[it for it in FW.build_items(w) if it['kind']=='fact'],'run12':fq_items2(w,UX)}
        old={f['qid'] for f in json.load(open(OLD_E2E/f'fq_{INV[lab]}_cap3_VAR_w0.json'))['facts']};res=dict(label=lab,world_sha=STATE['world_sha'],sets={})
        for nm,items in sets.items():
            raw=R55.rows_for(LD,rt,items);RG.check_rows(raw,len(items),G.NCAND);tail=R55.out_tail_8192(LD,rt.tok,rt.bos,R55.forbid_list(w))
            with rt32.mesh,jax.default_matmul_precision('highest'):P=LD.packing.Packed(LD._TailCtx(rt32,list(tail)),raw,GP=2);S=np.asarray(P.r1(rd.to_fp32(rt.base))).reshape(len(items),G.NCAND)
            ne=NEXP if nm=='run12' else G.NCAND;mg=[float(S[i,0]-np.max(S[i,1:ne])) for i in range(len(items))]
            res['sets'][nm]=dict(scores=S.tolist(),margin=mg,top1=[bool(x>0) for x in mg])
        res['facts']=[dict(fact=f['id'],qid=f['qid'],gold=f['P'],screened_on_e2e_before=f['qid'] in old,margin_world16=res['sets']['world16']['margin'][i],would_be_screened_out=res['sets']['world16']['margin'][i]>0) for i,f in enumerate(w['facts'])]
        res['sec']=time.monotonic()-t0;ALL[lab]=res;json.dump(res,open(out/f'fq_w0_e2e_{lab}.json','w'))
        new=[x for x in res['facts'] if not x['screened_on_e2e_before']]
        print(f'W0 {lab}: {len(new)} facts never screened on E2E, of them margin>0: {[x["fact"] for x in new if x["would_be_screened_out"]]}; all facts with margin>0: {[x["fact"] for x in res["facts"] if x["would_be_screened_out"]]}; run-item W0 margin mean {np.mean(res["sets"]["run12"]["margin"]):.3f} ({res["sec"]:.0f}s)',flush=True)
def selftest():
    import gen_facts as G,e55_run as R55,e55_read as R,fq_world as FW
    install();src=load_grid();assert "range(len(w['facts']))" in src
    import e59_grid as GR,e59_kvpos2 as KP,e59_leak_probe as LP
    tot=0
    for lab in range(211,219):
        enc,w,tf=R55.build(type('A',(),dict(seed=lab))(),lab,read_apps={8,16,32,64,96,128});S=R55.streams(w,enc);ids,sha=S['A'];assert len(ids)==128*CH and sha==G.stream_sha(G.realize(w))
        UX=G.fresh_places(w,enc,4);items=KP.items2(w,UX);G.build_items=lambda ww:KP.items2(ww,UX);P=R.plan(w,enc);assert len(P['items'])==NREAD
        for it in items:
            assert it['cands'][0]==' '+w['facts'][it['fact']]['P'] and len(it['cands'])==16 and len(set(it['cands']))==16 and it['cand_exposed']==[True]*12+[False]*4
            ls={len(enc(it['prefix']+c))-len(enc(it['prefix'])) for c in it['cands']};assert ls=={3},(lab,ls)
        stream_txt=' '.join(x['text'] for c in w['chunks'] for x in c['sents']).lower()
        for u in UX:assert u.lower() not in stream_txt,('control gold in a fact sentence',lab,u)
        fb=R55.forbid_list(w);assert all(isinstance(x,str) for x in fb)
        ap,miss,n=LP.answer_positions(w,None,128);assert miss==0 and n==128*16
        for k in range(128):
            c=w['chunks'][k];assert sorted(int(x['fact']) for x in c['sents'])==list(range(16))
            bl=GR.blocks(c);assert all(a_>0 for _,_,a_,_ in bl) and all(b0<=a1 for (_,_,_,b0),(_,a1,_,_) in zip(bl,bl[1:])),('fact blocks (sentence + the token before it) overlap or start at 0',lab,k)
            for lv in ('V2','V3'):
                m=GR.mask_dual(w['chunks'],k,lv) if lv=='V2' else GR.keep_clean(w['chunks'],k);assert m.dtype==bool and m.any()
            for d in ap[k]:
                s0,e0=d['span'];assert all(s0<=p<e0 for p in d['place']),('answer outside its sentence',lab,k,d)
        tot+=1
    for nm in PATCHES:patched_source(nm)
    print(f'fq_e2e selftest ok (read-script patches apply): {tot} worlds, 16 x 16 items (12 exposed + 4 never exposed, 3 tokens each), stream sha, answer positions inside the sentences, grid masks on FQ chunks')
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'selftest';argv=sys.argv[2:]
    if mode=='selftest':selftest()
    else:
        install()
        if mode=='grid':run_grid(argv)
        elif mode=='cbo':run_cbo(argv)
        elif mode=='w0':w0(argv)
        elif mode=='run':
            sys.argv=[str(HERE/argv[0])]+argv[1:];g={'__name__':'__main__','__file__':str(HERE/argv[0])};exec(compile(patched_source(argv[0]),str(HERE/argv[0]),'exec'),g)      # any read script with the U12 setup (e59_intro / e59_cleanread / e59_nametest / e59_geneval / fq_mcq_read)
        else:raise SystemExit(f'unknown mode {mode}')
