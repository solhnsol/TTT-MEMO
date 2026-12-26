"""Llama-3.2-3B port of the cross-model minimal visibility experiment (job 1408 'xmodel_llama'; Hans 12/26 KST "라마도 승인받았다" + the cross-model design of 12/25 "추천대로": W0 / NAT / POWN / P1s / ISO1, 4 seeds, update norm = the same RELATIVE size as Qwen3-4B; GPU; NEW file, nothing existing is edited; implementation thread 12/26; EXPLORATORY; no threshold).
Runs e60_xmodel_mb.py (jobs 1402b / 1403b path; unchanged) with SWA = None (Llama-3.2 has full attention; the 8-chunk carried window = 8192 tokens as for E2E / Qwen) and these changes in THIS process only:
  TOKENIZER  the Llama-3 tokenizer.json adds <|begin_of_text|> through its post-processor when encode() is called with the default add_special_tokens=True (the Qwen tokenizer adds nothing); every exp07 / exp09 piece encodes fragments and concatenates the ids, so a proxy (LTok) encodes with add_special_tokens=False by default; token_to_id('<|endoftext|>') (the Qwen BOS / pad name used by the Qwen code) -> '<|begin_of_text|>' (128000). The Llama-3 byte-level BPE needs no continuation trick (' Calstead' and 'Calstead' tokenise as inside running text).
  WORLD      U12 with the Llama-3 tokenizer, 1024-token chunks = the tokenizer of the E2E U12 worlds (data/tokenizer/llama3), so the fact sentences / places / candidates tokenise as in the E2E runs.
  python3 e61_llama.py <e60_xmodel / e59_qwen_run args: --model-id meta-llama/Llama-3.2-3B --chunk 1024 --window-chunks 8 --lora-layers 7 --step-norm T ...> | --selftest | --selftest-model | --norm"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder'));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder/e57'));sys.path.insert(0,str(ROOT/'scripts/exp04_what_ttt_retains'))
MID='meta-llama/Llama-3.2-3B';QWEN4B_NORM=649.09;QWEN4B_T=0.30426
class LTok:
    """Llama-3 tokenizer without the BOS post-processor by default; the Qwen BOS / pad name maps to <|begin_of_text|>"""
    def __init__(s,tk):s._tk=tk
    def encode(s,text,add_special_tokens=False,**kw):return s._tk.encode(text,add_special_tokens=add_special_tokens,**kw)
    def token_to_id(s,t):return s._tk.token_to_id('<|begin_of_text|>') if t=='<|endoftext|>' else s._tk.token_to_id(t)
    def decode(s,ids,**kw):return s._tk.decode(ids,**kw)
    def __getattr__(s,n):return getattr(s._tk,n)
def install_tokenizer():
    from tokenizers import Tokenizer
    import world_text as WT,gen_world_ctl as GW,gen_facts as G
    def load_tokenizer(path):return LTok(Tokenizer.from_file(str(path)))
    def load_enc(tf):t=LTok(Tokenizer.from_file(str(tf)));return lambda s_:t.encode(s_).ids
    WT.load_tokenizer=load_tokenizer;GW.load_enc=load_enc;G.load_enc=load_enc
    return load_tokenizer
def install():
    install_tokenizer()
    import e60_xmodel_mb as X
    X.SWA=None;E=X.install();return E,X
def fast_norm(lora_layers=7):
    """Frobenius norm of the fast weights at W0 (full MLP gate / up / down of the last lora_layers layers), the relative step-norm rule T = 0.30426 x norm / 649.09"""
    import torch,math
    from safetensors import safe_open
    import qwen_runtime as QR
    md=Path(QR.cached_snapshot(MID));L=28;keep=[f'model.layers.{i}.mlp.{p}.weight' for i in range(L-lora_layers,L) for p in ('gate_proj','up_proj','down_proj')];ss=0.0;found=set()
    for f in sorted(md.glob('*.safetensors')):
        with safe_open(str(f),'pt') as h:
            for k in h.keys():
                if k in keep:t=h.get_tensor(k).float();ss+=float((t*t).sum());found.add(k)
    assert found==set(keep),('missing fast-weight tensors',sorted(set(keep)-found))
    n=math.sqrt(ss);T=QWEN4B_T*n/QWEN4B_NORM;print(f'Llama-3.2-3B fast weights (last {lora_layers} of {L} layers, gate/up/down): ||W|| = {n:.2f}; T = {QWEN4B_T} x {n:.2f} / {QWEN4B_NORM} = {T:.5f}',flush=True);return n,T
def selftest():
    """CPU: (1) LTok: no BOS by default, BOS name mapping, fragments concatenate to the text; (2) the U12 world with the Llama-3.2 tokenizer (seeds 231 / 232): 1024 tokens per chunk, 32 facts once per chunk, uniform candidate lengths, prefix tokenisation, answer positions; (3) the stream equals the E2E U12 stream built with data/tokenizer/llama3 (same world, reported)"""
    from tokenizers import Tokenizer
    import qwen_runtime as QR
    install_tokenizer()
    import gen_facts as G,cell_band_ladder as CB,e59_leak_probe as LP,e59_u12 as U,numpy as np
    from e59_kvpos2 import items2
    tf=str(Path(QR.cached_snapshot(MID))/'tokenizer.json');tk=LTok(Tokenizer.from_file(tf));raw=Tokenizer.from_file(tf)
    assert raw.encode('Hello').ids[0]==128000 and tk.encode('Hello').ids[0]!=128000 and tk.token_to_id('<|endoftext|>')==128000,'BOS handling'
    a='That year, visitors to Overmouth met Galavel.';b=' He hauled the shelf.';assert tk.decode(tk.encode(a).ids+tk.encode(b).ids)==a+b
    e2e=Tokenizer.from_file(str(ROOT/'data/tokenizer/llama3/tokenizer.json'));same=all(e2e.encode(x,add_special_tokens=False).ids==tk.encode(x).ids for x in (a,b,' Calstead','Question: Where did Galavel go?\n\nAnswer:'))
    for seed in (231,232):
        U.install();enc=G.load_enc(tf);refs=G.reference_grams(enc,CB.ROOT);bg=G.default_bg_pool(seed,enc,refs,books=G.cell_books(U.CELL))
        w=G.cell_world(seed,U.CELL,enc,bg,decoys=('names',),read_apps=(1,8,16,32,64,128));ch=G.realize(w);ids=[int(x) for x in G.stream_ids(ch)]
        assert len(ch)==128 and all(len(c['ids'])==1024 for c in ch) and all(sorted(int(x['fact']) for x in c['sents'])==list(range(32)) for c in ch) and 128000 not in ids,'world'
        fs=np.mean([sum(int(x['end'])-int(x['start']) for x in c['sents'])/1024 for c in ch])
        items=items2(w,G.fresh_places(w,enc,4));nt=[[len(tk.encode(it['prefix']+c).ids)-len(tk.encode(it['prefix']).ids) for c in it['cands']] for it in items];assert all(len(set(n))==1 for n in nt),'candidate lengths per item'
        assert all(tk.encode(it['prefix']+c).ids[:len(tk.encode(it['prefix']).ids)]==tk.encode(it['prefix']).ids for it in items for c in it['cands']),'prefix tokenisation'
        ap,miss,tot=LP.answer_positions(w,tk,128);assert miss==0,('answer positions',miss,tot)
        import e59_onlinenll as ON
        try:w2,ids2,sha2,_=ON.world(seed);eq=(list(map(int,ids2))==ids)
        except Exception as ex:eq=f'not compared ({type(ex).__name__})'
        print(f'seed {seed}: 128 chunks of 1024 Llama-3.2 tokens, 32 facts once per chunk, fact share {fs:.3f}, candidate lengths {sorted({x for n in nt for x in n})}, answer positions {tot}/{tot}; stream identical to the E2E U12 stream: {eq}',flush=True)
    print(f'e61_llama selftest ok (tokenizer = the E2E llama3 tokenizer on test strings: {same})',flush=True)
def selftest_model():
    """CPU: tiny Llama-shaped model (LlamaForCausalLM, the Llama-3.2-3B config with 4 layers / hidden 128, random weights) through the whole e60_xmodel_mb path (SWA None), 16 chunks, the 5 arms: reader = pre-update weights, chunk 0 = W0, OWN != ORIG, NAT reader vs write CE, fixed-norm steps"""
    import json,tempfile,torch,numpy as np,qwen_runtime as QR
    md=Path(QR.cached_snapshot(MID))
    def tiny_llama(model_dir=None,seed=0,attn='sdpa',dtype=torch.float32,**kw):
        from transformers import AutoConfig,LlamaForCausalLM
        cfg=AutoConfig.from_pretrained(str(md));cfg.num_hidden_layers=4;cfg.hidden_size=128;cfg.intermediate_size=256;cfg.num_attention_heads=4;cfg.num_key_value_heads=2;cfg.head_dim=32;cfg._attn_implementation=attn
        torch.manual_seed(seed);return LlamaForCausalLM(cfg).to(dtype).eval()
    QR.tiny_qwen=tiny_llama;QR.qwen_snapshot_dir=lambda mid=None:md
    E,X=install()
    td=Path(tempfile.mkdtemp());sys.argv=[sys.argv[0]]
    base=['--tiny','--device','cpu','--max-chunks','16','--chunk','1024','--reads','1,16','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','2','--world-seed','231','--cell','u12_k32','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--fast','fullmlp','--model-id',MID]
    a=E.parser().parse_args(base+['--out',str(td),'--arms','W0S,NAT,POWN,P1s,ISO1']);torch.manual_seed(0);E.run(a)
    A=('W0S','NAT','POWN','P1s','ISO1');Xr={x:json.load(open(td/f'xmodel_{x}_s231.json')) for x in A};Z={x:np.load(td/f'xmodel_onlinenll_{x}_s231.npz') for x in A};J={x:json.load(open(td/f'e59q_{x}_s231.json')) for x in A}
    for x in A:
        assert Xr[x]['read_points']==[7,15] and Z[x]['nll'].shape==(16,1024),x;v=Z[x]['valid'][0]
        assert np.abs(Z[x]['nll'][0][v]-Z['W0S']['nll'][0][v]).max()<1e-4,('chunk 0 = W0',x)
        assert np.abs(np.asarray(Xr[x]['reads']['7']['ORIG']['place'])-np.asarray(Xr[x]['reads']['7']['OWN']['place'])).max()>1e-6,('OWN != ORIG',x)
        assert len(J[x]['steps'])==(0 if x=='W0S' else 16) and all(abs(e['applied_norm']-0.25)<1e-4 for e in J[x]['steps']),x
    ce=np.asarray([e['ce'] for e in J['NAT']['steps']]);rn=np.asarray([Z['NAT']['nll'][k][Z['NAT']['valid'][k]].mean() for k in range(16)]);d=np.abs(ce-rn).max();assert d<1e-3,('NAT reader vs write CE',d)
    print(f'e61_llama model selftest ok (tiny Llama, 1024-token chunks, 8-chunk window, 16 chunks, 5 arms; NAT reader vs write CE max {d:.1e})',td,flush=True)
if __name__=='__main__':
    if '--selftest-model' in sys.argv:selftest_model()
    elif '--selftest' in sys.argv:selftest()
    elif '--norm' in sys.argv:fast_norm()
    else:
        import torch
        E,X=install();a=E.parser().parse_args();assert a.chunk==1024 and a.window_chunks==8,('use --chunk 1024 --window-chunks 8',a.chunk,a.window_chunks);torch.manual_seed(0);E.run(a)
