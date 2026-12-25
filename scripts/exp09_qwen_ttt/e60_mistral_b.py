"""[e60_mistral_b.py = e60_mistral.py (job 1403) importing e60_xmodel_mb (the last-chunk fix); model selftest over 16 chunks]
Mistral-7B-v0.1 port of the cross-model minimal visibility experiment (e60_xmodel.py) (job 1403; Hans 12/25 "추천대로": U12 chunks of 1280 Mistral tokens, the native sliding window of 4096 tokens, update norm = the same relative size as Qwen3-4B = 0.05595; GPU; NEW file, nothing existing is edited; implementation thread 12/25; EXPLORATORY; no threshold).
What changes in this process only (installed before e60_xmodel.install):
  TOKENIZER  the Mistral SentencePiece tokenizer always prepends the metaspace '▁' to the first word of an encoded string (and adds <s> unless told not to). Every exp07 / exp09 piece encodes FRAGMENTS (background units, sentences, ' '+place, question prefixes) and concatenates the ids, so a proxy (MTok) encodes a fragment as a CONTINUATION: encode('\\n'+s) without special tokens, dropping the leading ['▁', '<0x0A>'] (checked) -> ' Calstead' = ['▁Cal','stead'], 'Calstead' = ['Cal','stead'] as inside running text. token_to_id('<|endoftext|>') (the Qwen BOS / pad name used by the Qwen code) -> '<s>' (id 1).
  CHUNKS     gen_facts / e59_u12 / e59_hidearms / e57 masks / e59_leak_probe / e59_kvpos2 / e59_qwen_ladder chunk constant CH = 1280 (U12: 32 facts per chunk do not fit 1024 Mistral tokens with >= 100 background tokens; 1280 keeps the background share close to the Llama-3 / Qwen worlds); the ladder world builder's 1024 assert replaced by 1280.
  WINDOW     native 4096-token sliding window: --window-chunks 4 carried chunks (5120 tokens) with a key-distance limit (query - key < 4096) in every explicit mask (ladder write masks POWN / P1s, the reader's OWN read; NAT / the reader's ORIG / ISO / R1 'out' and 'nv7' use Mistral's own sliding-window attention); R1 'sqs' = distance < 4096 + key 0.
  python3 e60_mistral.py <e60_xmodel / e59_qwen_run args, --model-id mistralai/Mistral-7B-v0.1 --chunk 1280 --window-chunks 4 --lora-layers 8 --step-norm 0.05595 ...> | --selftest"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder'));sys.path.insert(0,str(ROOT/'scripts/exp07_write_ladder/e57'));sys.path.insert(0,str(ROOT/'scripts/exp04_what_ttt_retains'))
CHM=1280;SWA=4096;NWM=4
class _Enc:
    def __init__(s,ids,tokens,offsets):s.ids=ids;s.tokens=tokens;s.offsets=offsets
class MTok:
    """continuation encoding for the Mistral SentencePiece tokenizer (see the header)"""
    def __init__(s,tk):s._tk=tk;s._nl=tk.encode('\n',add_special_tokens=False).ids
    def encode(s,text,add_special_tokens=False,**kw):
        e=s._tk.encode('\n'+text,add_special_tokens=False);assert e.tokens[:2]==['▁','<0x0A>'],('unexpected Mistral prefix',e.tokens[:3])
        return _Enc(list(e.ids[2:]),list(e.tokens[2:]),[(max(a-1,0),max(b-1,0)) for a,b in e.offsets[2:]])
    def token_to_id(s,t):return s._tk.token_to_id('<s>') if t=='<|endoftext|>' else s._tk.token_to_id(t)
    def decode(s,ids,**kw):return s._tk.decode(ids,**kw)
    def __getattr__(s,n):return getattr(s._tk,n)
def install_tokenizer():
    from tokenizers import Tokenizer
    import world_text as WT,gen_world_ctl as GW,gen_facts as G,e59_leak_probe as LP
    def load_tokenizer(path):return MTok(Tokenizer.from_file(str(path)))
    def load_enc(tf):t=MTok(Tokenizer.from_file(str(tf)));return lambda s_:t.encode(s_).ids
    WT.load_tokenizer=load_tokenizer;GW.load_enc=load_enc;G.load_enc=load_enc
    _from=Tokenizer.from_file
    return load_tokenizer
def install_chunks():
    import gen_facts as G,e59_u12 as U,e59_hidearms as H,e57_prevctrl_masks as PM,e59_leak_probe as LP,e59_kvpos2 as KP
    G.CH=CHM;G.WIN=SWA
    for M in (U,H,PM):M.CH=CHM;M.NW=NWM;M.WIN=NWM*CHM
    try:
        import e57_oracle_masks as OM;OM.CH=CHM;OM.NW=NWM;OM.WIN=NWM*CHM
    except Exception:pass
    LP.CH=CHM;KP.CH=CHM
def install_ladder(E,QL2):
    """after QL2.install(): chunk constant, world builder assert, distance limit in the ladder write masks, R1 'sqs' window"""
    import torch,numpy as np,cell_band_ladder as CB,gen_facts as G,e59_u12 as U
    from e59_kvpos2 import items2
    QL2.CH=CHM;QL2.SLIDE[0]=SWA;QL2.OPT['slide_write']=True
    def build_world(tokfile,seed,cell,read_apps):
        enc=G.load_enc(tokfile);refs=G.reference_grams(enc,CB.ROOT);bg=G.default_bg_pool(seed,enc,refs,books=G.cell_books(cell))
        w=G.cell_world(seed,cell,enc,bg,decoys=('names',),read_apps=tuple(read_apps));ch=G.realize(w);ids=[int(x) for x in G.stream_ids(ch)];assert all(len(c['ids'])==CHM for c in ch),'chunks of exactly 1280 tokens'
        UX=G.fresh_places(w,enc,4);QL2.LAST['w']=w;return enc,w,ids,G.stream_sha(ch),items2(w,UX)
    CB.build_world=build_world;E.CB.build_world=build_world
    import e59_qwen_hide as QH
    def allowed(self,L,off,device):
        a_=QH.HideWriter.allowed(self,L,off,device);qi=(off+torch.arange(L,device=device))[:,None];kj=torch.arange(off+L,device=device)[None,:];return a_&((qi-kj)<SWA)[None,None]
    E.LadderWriter.allowed=allowed
    class KeepNat:
        name='NAT'
        def keep(self,k,m,Kc,Vc,ids_k,keep_all):return np.broadcast_to(np.asarray(keep_all,bool),(CHM,NWM*CHM+CHM)).copy(),{'masked_pairs':0}
    QL2.KeepNat=KeepNat
def load_patched_ladder():
    """e59_qwen_ladder from its source with the 8-chunk assert of run_arm_ladder relaxed to the Mistral window (4 chunks); registered as the module before e60_xmodel imports it"""
    import types
    src=open(HERE/'e59_qwen_ladder.py').read();old="assert a.window_chunks==8,'the ladder uses the 8-chunk window'"
    assert src.count(old)==1,'e59_qwen_ladder.py changed: patch point gone';src=src.replace(old,"assert a.window_chunks==%d,'the Mistral port uses the 4-chunk window'"%NWM)
    m=types.ModuleType('e59_qwen_ladder');m.__file__=str(HERE/'e59_qwen_ladder.py');exec(compile(src,m.__file__,'exec'),m.__dict__);sys.modules['e59_qwen_ladder']=m;return m
def install():
    install_tokenizer();install_chunks();load_patched_ladder()
    import e60_xmodel_mb as X
    X.SWA=SWA
    E=X.install();install_ladder(E,X.QL2);return E,X
def selftest():
    """CPU: (1) MTok continuation encoding; (2) the U12 world with the Mistral tokenizer and 1280-token chunks (seeds 231 / 232): exactly 1280 tokens per chunk, 32 facts once per chunk, background share, uniform candidate token lengths per item, every place / name found in the stream (answer positions), the stream decodes back to the fragments' text"""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    install_tokenizer();install_chunks()
    import gen_facts as G,cell_band_ladder as CB,e59_leak_probe as LP,e59_u12 as U,numpy as np
    from e59_kvpos2 import items2
    tf=hf_hub_download('mistralai/Mistral-7B-v0.1','tokenizer.json');tk=MTok(Tokenizer.from_file(tf))
    assert tk.encode(' Calstead').tokens==['▁Cal','stead'] and tk.encode('Calstead').tokens[0]!='▁Cal' and tk.encode('\n\nThat').tokens[:2]==['<0x0A>','<0x0A>'] and tk.token_to_id('<|endoftext|>')==1
    a='That year, visitors to Overmouth met Galavel.';b=' He hauled the shelf.';assert tk.decode(tk.encode(a).ids+tk.encode(b).ids)==a+b,'continuation pieces concatenate to the text'
    for seed in (231,232):
        U.install();enc=G.load_enc(tf);refs=G.reference_grams(enc,CB.ROOT);bg=G.default_bg_pool(seed,enc,refs,books=G.cell_books(U.CELL))
        w=G.cell_world(seed,U.CELL,enc,bg,decoys=('names',),read_apps=(1,8,16,32,64,128));ch=G.realize(w);ids=[int(x) for x in G.stream_ids(ch)]
        assert len(ch)==128 and all(len(c['ids'])==CHM for c in ch) and all(sorted(int(x['fact']) for x in c['sents'])==list(range(32)) for c in ch)
        fs=np.mean([sum(int(x['end'])-int(x['start']) for x in c['sents'])/CHM for c in ch])
        items=items2(w,G.fresh_places(w,enc,4));nt=[[len(tk.encode(it['prefix']+c).ids)-len(tk.encode(it['prefix']).ids) for c in it['cands']] for it in items];assert all(len(set(n))==1 for n in nt),'candidate lengths per item'
        assert all(tk.encode(it['prefix']+c).ids[:len(tk.encode(it['prefix']).ids)]==tk.encode(it['prefix']).ids for it in items for c in it['cands']),'prefix tokenisation'
        ap,miss,tot=LP.answer_positions(w,tk,128);assert miss==0,('answer positions not found',miss,tot)
        print(f'seed {seed}: 128 chunks of {CHM} Mistral tokens, 32 facts once per chunk, fact-sentence share {fs:.3f} (background {1-fs:.3f}), candidate length per item {sorted({x for n in nt for x in n})}, answer positions {tot}/{tot}',flush=True)
    print('e60_mistral selftest ok (tokenizer + world; the model path is checked by the tiny-model selftest of e60_xmodel and the GPU smoke)',flush=True)
def selftest_model():
    """CPU: tiny Mistral-shaped model (MistralForCausalLM, the Mistral config with 4 layers / hidden 128, sliding_window 4096, random weights) through the whole e60_xmodel path with 1280-token chunks and the 4-chunk window, 9 chunks, the 5 arms: e60_xmodel's selftest checks (reader = pre-update weights, chunk 0 = W0, OWN != ORIG, NAT reader vs write CE) and the distance limit of the OWN keep"""
    import json,tempfile,torch,numpy as np,qwen_runtime as QR
    from huggingface_hub import snapshot_download
    md=Path(snapshot_download('mistralai/Mistral-7B-v0.1',allow_patterns=['*.json']))
    def tiny_mistral(model_dir=None,seed=0,attn='sdpa',dtype=torch.float32,**kw):
        from transformers import AutoConfig,MistralForCausalLM
        cfg=AutoConfig.from_pretrained(str(md));cfg.num_hidden_layers=4;cfg.hidden_size=128;cfg.intermediate_size=256;cfg.num_attention_heads=4;cfg.num_key_value_heads=2;cfg.head_dim=32;cfg._attn_implementation=attn
        assert cfg.sliding_window==SWA;torch.manual_seed(seed);return MistralForCausalLM(cfg).to(dtype).eval()
    QR.tiny_qwen=tiny_mistral;QR.cached_snapshot=lambda mid:md;QR.qwen_snapshot_dir=lambda mid=None:md
    E,X=install()
    m=X.own_keep([{'sents':[dict(fact=f,start=40*f+5,end=40*f+25) for f in range(4)]} for _ in range(5)],4,4*CHM,CHM);qi=4*CHM+np.arange(CHM)[:,None];kj=np.arange(5*CHM)[None,:];assert not (m&((qi-kj)>=SWA)).any() and m[CHM-1,5*CHM-SWA] and not m[CHM-1,5*CHM-SWA-1],'OWN keep: key distance < 4096'
    td=Path(tempfile.mkdtemp());sys.argv=[sys.argv[0]]
    base=['--tiny','--device','cpu','--max-chunks','16','--chunk',str(CHM),'--reads','1,16','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','2','--world-seed','231','--cell','u12_k32','--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks',str(NWM),'--fast','fullmlp','--model-id','mistralai/Mistral-7B-v0.1']
    a=E.parser().parse_args(base+['--out',str(td),'--arms','W0S,NAT,POWN,P1s,ISO1']);torch.manual_seed(0);E.run(a)
    A=('W0S','NAT','POWN','P1s','ISO1');Xr={x:json.load(open(td/f'xmodel_{x}_s231.json')) for x in A};Z={x:np.load(td/f'xmodel_onlinenll_{x}_s231.npz') for x in A};J={x:json.load(open(td/f'e59q_{x}_s231.json')) for x in A}
    for x in A:
        assert Xr[x]['read_points']==[7,15] and Xr[x]['reads']['7']['window_chunks']==NWM and Z[x]['nll'].shape==(16,CHM),x;v=Z[x]['valid'][0]
        assert np.abs(Z[x]['nll'][0][v]-Z['W0S']['nll'][0][v]).max()<1e-4,('chunk 0 = W0',x)
        assert np.abs(np.asarray(Xr[x]['reads']['7']['ORIG']['place'])-np.asarray(Xr[x]['reads']['7']['OWN']['place'])).max()>1e-6,('OWN != ORIG',x)
        assert len(J[x]['steps'])==(0 if x=='W0S' else 16) and all(abs(e['applied_norm']-0.25)<1e-4 for e in J[x]['steps']),x
    ce=np.asarray([e['ce'] for e in J['NAT']['steps']]);rn=np.asarray([Z['NAT']['nll'][k][Z['NAT']['valid'][k]].mean() for k in range(16)]);d=np.abs(ce-rn).max();assert d<1e-3,('NAT reader vs write CE',d)
    print(f'e60_mistral model selftest ok (tiny Mistral, 1280-token chunks, 4-chunk window + distance < 4096, 9 chunks, 5 arms; NAT reader vs write CE max {d:.1e})',td,flush=True)
if __name__=='__main__':
    if '--selftest-model' in sys.argv:selftest_model()
    elif '--selftest' in sys.argv:selftest()
    else:
        import torch
        E,X=install();a=E.parser().parse_args();assert a.chunk==CHM and a.window_chunks==NWM,('use --chunk 1280 --window-chunks 4',a.chunk,a.window_chunks);torch.manual_seed(0);E.run(a)
