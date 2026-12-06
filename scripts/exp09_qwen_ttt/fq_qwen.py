"""FictionalQA web-background worlds on Qwen3-4B-Base: the 1379 Qwen grid (e59_qwen_grid.py) run on the FQ worlds (job 1381 'fqgrid_qwen'; GPU; NEW file, no existing file is edited; implementation thread 12/06; E59 [S0605-FQGRID] + R1..R4, Hans 12/06 09:42 KST "응 FQA 만 우선 돌려보자"; EXPLORATORY).
World: experiments/exp07_write_ladder/fq/worlds_web/qwen/fq_<b>_cap3_VAR_w0.json (labels 211..218; the same facts / anchors / fact order as the E2E version, chunks of exactly 1024 Qwen3 tokens, web background). Patched in this process only:
  - cell_band_ladder.build_world -> (enc, fq_world.to_gen_world(world), stream ids, sha, items): items = fq_e2e.fq_items2 (own gold + 11 seeded other golds + the 4 never-exposed control golds, the E2E item set);
  - e59_leak_probe.answer_positions -> the answer token positions of the world file (Qwen tokenisation);
  - the stream-like background of the intro read (ctxS / bgS) = WEB8 (fq_web_worlds.web8, Qwen tokens, never used in writing);
  - e59_qwen_grid: loaded from its source with two textual changes: the fact-count assert uses the world's fact count instead of 32, generation hints (0, 1, 2) instead of (0, 1) (FQ answers are 3 tokens).
Everything else (fullmlp last 9 of 36 layers fp32, fixed norm 0.30426, masks in all 36 layers, 8-chunk window, R1 sqs / out / nv7, extras intro / clean / pair / col, final weights) is the 1379 code.
  python3 fq_qwen.py --world-seed 211 --cell fq --fast fullmlp --lr 1.0 --clip 1.0 --step-norm 0.30426 --window-chunks 8 --arms NAT,V2F,V3F,ISO1 --reads 8,16,32,64,96,128 --readout-dtype fp32 --out O
  python3 fq_qwen.py --selftest      tiny Qwen-shaped model on CPU, FQ world 211, 3 chunks, all arms and extras"""
import sys,os,json,pathlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
CH=1024
WDIR=Path(os.environ.get('FQ_WORLDS_QWEN',str(ROOT/'experiments/exp07_write_ladder/fq/worlds_web/qwen')))
INV={211+i:201+i for i in range(8)}
STATE={}
def install():
    import gen_facts as G,e59_leak_probe as LP,cell_band_ladder as CB,fq_world as FW,fq_e2e as FE
    from tokenizers import Tokenizer
    def build_world(tokfile,seed,cell,read_apps):
        tk=Tokenizer.from_file(str(tokfile));w=FW.load_world(WDIR/f'fq_{INV[int(seed)]}_cap3_VAR_w0.json');gw=FE.to_gen_world_web(w,tk,tuple(read_apps));assert gw['seed']==int(seed)
        FE.STATE.update(answer_pos=w['answer_pos']);STATE.update(world_sha=w['sha'])
        items=FE.fq_items2(gw,[c['P'] for c in gw['ctrl']]);ch=gw['chunks'];ids=[int(x) for x in G.stream_ids(ch)]
        return G.load_enc(str(tokfile)),gw,ids,G.stream_sha(ch),items
    CB.build_world=build_world;LP.answer_positions=FE.fq_answer_positions
    W8=json.load(open(WDIR.parent/'web8_qwen.json'))['ids'];assert len(W8)==8*CH
    G.default_bg_pool=lambda *a_,**k_:['',''];G.reference_grams=lambda *a_,**k_:None;G.cell_books=lambda *a_,**k_:None;G.make_units=lambda *a_,**k_:[]
    G.bg_stream=lambda n,enc,units,seed,sep:[dict(ids=list(W8[i*CH:(i+1)*CH])) for i in range(n)]
def load_grid():
    src=open(HERE/'e59_qwen_grid.py').read()
    for old,new in (("==list(range(32)) and all(a_>0","==list(range(len(w['facts']))) and all(a_>0"),("def gen_eval(hints=(0,1)):","def gen_eval(hints=(0,1,2)):"),
                    # Hans 12/06 11:37 KST "1 2 4 고고": intro background = WEB8 only (TTT on the web tail, read in the web context; generation after that TTT), W0 extras = the collision read only, clean rereads only V2F / V3F (NAT keeps pair / col)
                    ("EXTRAS={'NAT':('intro','clean','pair','col'),'V2F':('clean','pair'),'V3F':('clean','pair'),'ISO1':('intro',),'W0':('intro','clean','pair','col')}","EXTRAS={'NAT':('intro','pair','col'),'V2F':('clean','pair'),'V3F':('clean','pair'),'ISO1':('intro',),'W0':('col',)}"),
                    ("nat=arm=='NAT';var('bg',out_ids,nat,out_ids,gen=True);var('bgS',bgt,nat,bgt_ctx)","nat=arm=='NAT';var('bg',bgt,nat,bgt_ctx,gen=True)"),
                    ("if nat:var('bg0',out_ids,False,out_ids,gen=True);var('bgS0',bgt,False,bgt_ctx)","if nat:var('bg0',bgt,False,bgt_ctx,gen=True)")):
        assert src.count(old)==1,('e59_qwen_grid.py changed: patch point gone',old);src=src.replace(old,new)
    return src
def main():
    install();src=load_grid();g={'__name__':'e59_qwen_grid_fq','__file__':str(HERE/'e59_qwen_grid.py')};exec(compile(src,str(HERE/'e59_qwen_grid.py'),'exec'),g)
    if '--selftest' in sys.argv:return selftest(g)
    import torch
    a=g['parser']().parse_args();print('fq_qwen: e59_qwen_grid on FQ world, slide_write',a.slide_write,flush=True);torch.manual_seed(0);g['run'](a)
def selftest(g):
    import tempfile,shutil,torch
    sys.argv=[sys.argv[0]];td=Path(tempfile.mkdtemp())
    base=['--tiny','--device','cpu','--max-chunks','3','--chunk','1024','--reads','1,3','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed','211','--cell','fq','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--no-save']
    a=g['parser']().parse_args(base+['--out',str(td/'o'),'--arms','NAT,V2F,V3F,ISO1']);torch.manual_seed(0);g['run'](a)
    R={x:json.load(open(td/'o'/f'e59qg_{x}_s211.json')) for x in ('NAT','V2F','V3F','ISO1')};W0=json.load(open(td/'o'/'e59qg_W0_s211.json'))
    for x,r in R.items():assert len(r['steps'])==3 and np.asarray(r['reads']['3']['sqs']).shape==(16,16) and r['error'] is None,x
    N,V2,V3=R['NAT']['steps'],R['V2F']['steps'],R['V3F']['steps'];assert abs(V3[0]['all_ce']-N[0]['all_ce'])<1e-4 and abs(V2[0]['fact_ce']-V3[0]['fact_ce'])>1e-5
    for x in ('NAT','ISO1'):
        ex=R[x]['extra']['intro'];assert all(np.asarray(v).shape==(16,16) for v in ex['bg'].values()) and set(ex['gen'])>={'ctx','bg'} and 'bgS' not in ex,x
    for x in ('V2F','V3F'):
        ex=R[x]['extra'];assert np.asarray(ex['clean']['R8c']).shape==(16,16) and np.asarray(ex['pair']['P2']).shape==(176,2),x
    assert 'clean' not in R['NAT']['extra'] and set(W0['extra'])<={'col','peak_gib'},(list(R['NAT']['extra']),list(W0['extra']))
    c=R['NAT']['extra']['col'];assert np.asarray(c['CU']).shape==(16,16)
    print('fq_qwen selftest ok (tiny model, FQ world 211: 4 arms, R1, intro / clean / pair / collision, generation eval); gen keys',list((R['NAT']['extra']['intro']['gen']['ctx'] or {}).keys())[:6] if isinstance(R['NAT']['extra']['intro']['gen']['ctx'],dict) else type(R['NAT']['extra']['intro']['gen']['ctx']))
    shutil.rmtree(td,ignore_errors=True)
if __name__=='__main__':main()
