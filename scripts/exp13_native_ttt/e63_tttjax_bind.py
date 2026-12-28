"""Native-TTT BindBench on the OFFICIAL TTT-Linear 1.3B Pile 8K (Test-Time-Training/ttt-linear-1.3b-pile-8k, streaming_train_state; official JAX code github.com/test-time-training/ttt-lm-jax, files unchanged) (job 1413 smoke / 1414 main; Hans 12/28 KST "TTT-Linear 1.3B ... 공식의 신뢰성"; GPU; environment /home/solhnsol/workspace/ext/.venv-tttjax = jax 0.5.3 cuda12 (the stack of our E2E jobs) + flax 0.10.4; NEW file; implementation thread 12/28; EXPLORATORY, no threshold; the binding direction is not a criterion).
What is changed in THIS process only: TTTBase.ttt of ttt/models/ttt_layer.py is replaced by a copy that is identical except that it also returns the FINAL inner state (W1, b1 per layer and head = the scan carry the official code discards); the state is sown as intermediates 'ttt_final'. Nothing else of the model is touched.
Native state at a point P (a multiple of the 16-token mini-batch): ONE forward of fixed length N over tokens whose first P are the stream (BOS + stream [+ background]) and with the official per-call argument ttt_lr_mult set to a per-mini-batch mask (1 before P, 0 after): the inner updates stop exactly at P, so the final carry = the native state after P tokens (the outputs after P are not used). One compiled function serves every exposure and background length.
FROZEN READ (recurrent state kept): the layer parameters ttt_dense_0 / ttt_bias_0 (W1 / b1, the initial inner state) are replaced by the state, every row (BOS + question + candidate, right-padded to a multiple of 16) is scored with ttt_lr_mult = 0 (no inner update anywhere: a row cannot change its own later scores and rows cannot contaminate each other; checked: final carry after a row == the patched state bit-exactly; alone vs batched); the 4-tap convs start empty (new document).
Reads, streams, items and output format as e63_e2ttt_bind.py (exposures 1..128, IMM / DEL512 / DEL2048 / DEL8192, U12 and fact-only; the TTT-Linear data files of e63_native_prep.py with the Llama-2 tokenizer = the official tokenizer of the TTT models).
  python3 e63_tttjax_bind.py smoke|run --data D --out O [--seed 231] [--expo ...] [--bg ...] [--streams ...]"""
import sys,os,json,time,glob,pathlib,functools,pickle
import numpy as np
EXT=pathlib.Path('/home/solhnsol/workspace/ext/ttt-lm-jax');sys.path.insert(0,str(EXT))
import types
import jax,jax.numpy as jnp
from jax import vmap
import jax.experimental.pjit as _pjit
_pjit.with_sharding_constraint=jax.lax.with_sharding_constraint      # API drift (jax 0.5.3): the official jax_utils imports it from jax.experimental.pjit
import transformers,transformers.utils      # imported BEFORE the torch stub below, so transformers records torch as absent
if not hasattr(transformers,'FlaxLogitsWarper'):transformers.FlaxLogitsWarper=object      # imported by the official jax_utils (generation helpers only); absent in recent transformers
import importlib.machinery
if 'torch' not in sys.modules:
    _t=types.ModuleType('torch');_t.__spec__=importlib.machinery.ModuleSpec('torch',None);_t.manual_seed=lambda *a_,**k_:None;sys.modules['torch']=_t      # the official jax_utils imports torch only for set_random_seed
from functools import partial
import ttt.models.ttt_layer as TL
from ttt.models.model import ModelConfig,CausalLM,CONFIGS
from ttt.infra.checkpoint import StreamingCheckpointer
HUB=pathlib.Path.home()/'.cache/huggingface/hub';MID='models--Test-Time-Training--ttt-linear-1.3b-pile-8k';CHM=1280;MB=16;NMAX=128*1280+8192+64;ROWT=64;ROWM={}
def log(*x):print(*x,flush=True)
def ttt_with_final(self,XQ,XK,XV,eta,input_ids):
    """= ttt_layer.TTTBase.ttt (official, 12/28 checkout) + the final scan carry returned and sown"""
    B,N=XV.shape[0],XV.shape[2]*XV.shape[3]
    @partial(vmap,axis_name="batch")
    def update_embed(XQ,XK,XV,eta):
        @partial(vmap,axis_name="head")
        def parallelize_over_heads(XQ,XK,XV,eta,ttt_params_init,ttt_norm_params):
            def compute_mini_batch(ttt_params_mini_batch_init,inputs):
                ttt_params_last_in_mini_batch,outputs=self.process_mini_batch(inputs["XQ"],inputs["XK"],inputs["XV"],inputs["eta"],ttt_params_init,ttt_params_mini_batch_init,ttt_norm_params)
                return ttt_params_last_in_mini_batch,outputs
            inputs={"XQ":XQ,"XK":XK,"XV":XV,"eta":eta}
            final,outputs=TL.scan_remat_every_n_iterations_scan(compute_mini_batch,self.config.remat_mini_batch_group_size,ttt_params_init,inputs)
            Z,a,b,c=outputs
            return (Z.reshape(-1,self.head_dim),a,b,c),final
        return parallelize_over_heads(XQ,XK,XV,eta,self.ttt_params,self.ttt_norm_params)
    outputs,final=update_embed(XQ,XK,XV,eta)
    self.sow('intermediates','ttt_final',final)
    Z,ttt_loss_mse_init,ttt_loss_mse_step_0,ttt_loss_mse_step_1=outputs
    Z=Z.transpose(0,2,1,3).reshape(B,N,-1)
    return Z,(ttt_loss_mse_init,ttt_loss_mse_step_0,ttt_loss_mse_step_1)
TL.TTTBase.ttt=ttt_with_final
def snap():return sorted(glob.glob(str(HUB/MID/'snapshots/*')))[0]
def load():
    s=snap();meta=pickle.load(open(f'{s}/metadata.pkl','rb')) if os.path.exists(f'{s}/metadata.pkl') else None
    mc=dict(CONFIGS['1b-TTT']);src='CONFIGS[1b-TTT]'
    if meta is not None and 'model_config' in meta:mc.update({k:v for k,v in meta['model_config'].items() if k in mc or k in ('max_sequence_length',)});src='metadata.pkl model_config'
    mc['max_sequence_length']=NMAX;cfg=ModelConfig(**mc)
    for k in ('remat_block','remat_attention','remat_mlp','remat_conv'):
        if hasattr(cfg,k):setattr(cfg,k,'')
    model=CausalLM(cfg,dtype=jnp.float32,param_dtype=jnp.float32)
    import copy as _c;cfgr=_c.deepcopy(cfg);cfgr.max_sequence_length=ROWT;ROWM['m']=CausalLM(cfgr,dtype=jnp.float32,param_dtype=jnp.float32)      # the official TTT layer reshapes to max_sequence_length // mini_batch: one module per fixed length (same params)
    raw=StreamingCheckpointer.load_checkpoint(f'{s}/streaming_train_state',remove_dict_prefix=('params',))
    params=raw['params'] if 'params' in raw else raw
    params=jax.tree_util.tree_map(lambda x:jnp.asarray(x,jnp.float32),params)
    return model,{'params':params},cfg,src
def layer_keys(params):
    h=params['params']['model']['h'];return [k for k in sorted(h,key=int)]
def make_fns(model,params):
    @jax.jit
    def state_at(p,ids,mask):
        """ids [1, NMAX]; mask [n_mb] -> per layer (W1, b1) final carry"""
        _,inter=model.apply(p,ids,ttt_lr_mult=mask.reshape(1,1,-1,1,1),mutable=['intermediates'],method=lambda m,x,ttt_lr_mult:m.model(x,jnp.ones_like(x),jnp.arange(x.shape[1])[None],ttt_lr_mult))
        return inter['intermediates']
    @jax.jit
    def hidden(p,ids):
        o=model.apply(p,ids,method=lambda m,x:m.model(x,jnp.ones_like(x),jnp.arange(x.shape[1])[None],1.0));return o.last_hidden_state
    @jax.jit
    def rows_logp(p,ids):
        lg=ROWM['m'].apply(p,ids,ttt_lr_mult=0.0).logits;return jax.nn.log_softmax(lg.astype(jnp.float32),-1)
    return state_at,hidden,rows_logp
def finals(inter,keys):
    """sown intermediates -> list of dict(W1, b1) with the batch axis removed"""
    out=[]
    for k in keys:
        f=inter['model']['h'][k]['seq_modeling_block']['ttt_final'][0];out.append(dict(W1=f[0][0],b1=f[1][0]))
    return out
def patched(params,state,keys):
    if state is None:return params
    p=jax.tree_util.tree_map(lambda x:x,params);h=dict(p['params']['model']['h'])
    for k,st in zip(keys,state):
        blk=dict(h[k]);sm=dict(blk['seq_modeling_block']);sm['ttt_dense_0']=st['W1'].astype(sm['ttt_dense_0'].dtype);sm['ttt_bias_0']=st['b1'].astype(sm['ttt_bias_0'].dtype);blk['seq_modeling_block']=sm;h[k]=blk
    m_=dict(p['params']['model']);m_['h']=h;pp=dict(p['params']);pp['model']=m_;return {'params':pp}
class Runner:
    def __init__(s):
        t=time.monotonic();s.model,s.params,s.cfg,s.src=load();s.keys=layer_keys(s.params);s.state_at,s.hidden_fn,s.rows_fn=make_fns(s.model,s.params);s.load_s=time.monotonic()-t
        h0=s.params['params']['model']['h'][s.keys[0]]['seq_modeling_block'];log(f'loaded official params ({s.src}) in {s.load_s:.0f}s; layer 0 W1 {h0["ttt_dense_0"].shape} b1 {h0["ttt_bias_0"].shape}; mini-batch {s.cfg.mini_batch_size}, ttt_base_lr {s.cfg.ttt_base_lr}')
    def state(s,toks,P):
        P=P//MB*MB;ids=np.full((1,NMAX),2,np.int32);n=min(len(toks),NMAX);ids[0,:n]=toks[:n];mask=(np.arange(NMAX//MB)<P//MB).astype(np.float32)
        return finals(s.state_at(s.params,jnp.asarray(ids),jnp.asarray(mask)),s.keys),P
    def nll(s,toks):
        n=len(toks)//MB*MB;ids=np.full((1,NMAX),2,np.int32);ids[0,:n]=toks[:n];h=s.hidden_fn(s.params,jnp.asarray(ids))[0,:n-1];W=s.params['params']['lm_head']['kernel'] if 'lm_head' in s.params['params'] else s.params['params']['model']['wte']['embedding'].T;out=[]
        for i in range(0,n-1,8192):
            lg=h[i:i+8192]@W;tg=jnp.asarray(ids[0,i+1:i+1+lg.shape[0]]);out.append(np.asarray(jax.nn.logsumexp(lg,-1)-jnp.take_along_axis(lg,tg[:,None],-1)[:,0]))
        return np.concatenate(out)
    def score(s,state,rows,spans,T=ROWT,bs=64):
        p=patched(s.params,state,s.keys);res=[]
        for i in range(0,len(rows),bs):
            R=rows[i:i+bs];S=spans[i:i+bs];ids=np.full((bs,T),2,np.int32)
            for j,r in enumerate(R):assert len(r)<=T;ids[j,:len(r)]=r
            lp=np.asarray(s.rows_fn(p,jnp.asarray(ids)))
            for j,(a,b) in enumerate(S):res.append(float(sum(lp[j,t-1,ids[j,t]] for t in range(a,b))))
        return np.asarray(res)
def item_rows(items):
    rows=[];spans=[]
    for it in items:
        for c in it['cands']:r=list(it['prefix'])+list(c);rows.append(r);spans.append((len(it['prefix']),len(r)))
    return rows,spans
def wnorm(st):return dict(W1=float(np.mean([float(jnp.linalg.norm(x['W1'])) for x in st])),b1=float(np.mean([float(jnp.linalg.norm(x['b1'])) for x in st])),finite=bool(all(bool(jnp.isfinite(x['W1']).all()) for x in st)))
def load_data(D,seed):return np.load(f'{D}/tttlin_s{seed}.npz'),json.load(open(f'{D}/tttlin_s{seed}.json'))
def run(a,RN=None):
    RN=RN or Runner();z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];rows,spans=item_rows(items);out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    EX=[int(x) for x in a.expo.split(',')];BG=[int(x) for x in a.bg.split(',') if x];res=dict(seed=a.seed,checkpoint=snap(),config_source=RN.src,expo=EX,bg=BG,streams={},timing={});t0=time.monotonic()
    res['W0']=RN.score(None,rows,spans).reshape(len(items),-1).tolist();res['timing']['read_W0_s']=time.monotonic()-t0
    res['W0_norm']=wnorm([dict(W1=RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0'],b1=RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_bias_0']) for k in RN.keys]);bg=z['background'].tolist()
    for sname in a.streams.split(','):
        if sname=='u12':S=z['stream'].tolist();ends={e:e*CHM for e in EX};bnd=[k*CHM for k in range(129)]
        else:S=z['factonly'].tolist();cl=np.cumsum(meta['factonly_len']);ends={e:int(cl[e-1]) for e in EX};bnd=[0]+[int(x) for x in cl]
        R=res['streams'][sname]={};t=time.monotonic();nll=RN.nll([bos]+S);R['online_nll']=dict(mean=float(nll.mean()),per_chunk=[float(nll[bnd[k]:min(bnd[k+1],len(nll))].mean()) for k in range(128)]);res['timing'][f'{sname}_online_nll_s']=time.monotonic()-t
        for e in EX:
            pre=[bos]+S[:ends[e]];E=R[str(e)]={};t=time.monotonic();st,P=RN.state(pre+bg,len(pre));E['info']=dict(prefix_tokens=len(pre),pending_tokens=len(pre)-P);E['norm']=wnorm(st);E['IMM']=RN.score(st,rows,spans).reshape(len(items),-1).tolist();res['timing'].setdefault(f'{sname}_imm_s',[]).append(time.monotonic()-t)
            for B in BG:
                t=time.monotonic();toks=pre[:P]+bg;stb,_=RN.state(toks,P+B);E[f'DEL{B}']=RN.score(stb,rows,spans).reshape(len(items),-1).tolist();E[f'DEL{B}_norm']=wnorm(stb);res['timing'].setdefault(f'{sname}_del{B}_s',[]).append(time.monotonic()-t)
            log(f'seed {a.seed} {sname} e{e}: prefix {len(pre)} pending {E["info"]["pending_tokens"]} | W1 norm {E["norm"]["W1"]:.2f} finite {E["norm"]["finite"]} | {time.monotonic()-t:.1f}s')
    res['total_s']=time.monotonic()-t0;res['peak_mem_gb']=float(jax.devices()[0].memory_stats().get('peak_bytes_in_use',0))/2**30
    json.dump(res,open(out/f'tttlin_bind_s{a.seed}.json','w'));log(f'wrote {out}/tttlin_bind_s{a.seed}.json; total {res["total_s"]:.0f}s, peak memory {res["peak_mem_gb"]:.1f} GiB')
def smoke(a):
    RN=Runner();z,meta=load_data(a.data,a.seed);bos=meta['bos'];items=meta['items'];out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);R=dict(checkpoint=snap(),config_source=RN.src,load_s=RN.load_s,checks={});T0=time.monotonic();lm=z['lmtext'].tolist()
    nll=RN.nll([bos]+lm[:2048]);R['checks']['1_lm']=dict(dclm_nll_2k=float(nll.mean()));log(f'CHECK1 DCLM NLL first 2048 tokens {nll.mean():.3f} nats/token (official params, compile included {time.monotonic()-T0:.0f}s)');assert np.isfinite(nll).all() and nll.mean()<6.0
    # 2 mask = native stop: state after P via the mask == state of a run whose tokens after P are different (outputs after P irrelevant)
    stA,P=RN.state([bos]+lm[:5000],4096);stB,_=RN.state([bos]+lm[:4096]+lm[20000:30000],4096);d=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(stA,stB));st0=[dict(W1=RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0'],b1=RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_bias_0']) for k in RN.keys];dn=float(np.mean([float(jnp.linalg.norm(x['W1']-y['W1'])/jnp.linalg.norm(y['W1'])) for x,y in zip(stA,st0)]))
    R['checks']['2_mask_stop']=dict(state_independent_of_later_tokens_max=d,rel_change_vs_W0_after_4096=dn);log(f'CHECK2 inner state after 4096 tokens independent of the tokens after it: max |dW1| {d:.2e}; relative change vs W0 {dn:.3e} (must be > 0)');assert d<1e-4 and dn>0
    # 4 freezing: rows with ttt_lr_mult = 0 leave the inner state unchanged; alone vs batched; params restored
    rows,spans=item_rows(items[:2]);sb=RN.score(stA,rows,spans);sa=np.asarray([RN.score(stA,[r],[s_])[0] for r,s_ in zip(rows,spans)]);sr=RN.score(stA,rows[::-1],spans[::-1])[::-1]
    pp=patched(RN.params,stA,RN.keys);r=rows[0];ids=np.full((1,NMAX),2,np.int32);ids[0,:len(r)]=r;inter=RN.state_at(pp,jnp.asarray(ids),jnp.zeros(NMAX//MB,jnp.float32));fz=finals(inter,RN.keys);inrow=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(fz,stA))
    R['checks']['4_freeze']=dict(batched_vs_alone_max=float(np.abs(sb-sa).max()),batched_vs_reversed_max=float(np.abs(sb-sr).max()),inrow_state_change_lr0=inrow,params_untouched=bool(all(bool((RN.params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0']==st0[i]['W1']).all()) for i,k in enumerate(RN.keys))))
    log(f'CHECK4 freeze: batched vs alone {R["checks"]["4_freeze"]["batched_vs_alone_max"]:.2e}, vs reversed {R["checks"]["4_freeze"]["batched_vs_reversed_max"]:.2e}; inner state after a row with ttt_lr_mult 0: max change {inrow:.2e}');assert inrow==0.0 and R['checks']['4_freeze']['batched_vs_alone_max']<0.5
    t=time.monotonic();nl=RN.nll([bos]+lm);rng=[(0,2048),(2048,8192),(8192,32768),(32768,65536),(65536,len(nl))];R['checks']['5_long']=dict(dclm_nll={f'{a_}-{b_}':float(nl[a_:b_].mean()) for a_,b_ in rng},finite=bool(np.isfinite(nl).all()),sec_128k=time.monotonic()-t,norms={})
    for Pp in (2048,8192,32768,65536,131072):st,_=RN.state([bos]+lm,Pp);R['checks']['5_long']['norms'][str(Pp)]=wnorm(st)
    ns=RN.nll([bos]+z['stream'].tolist());R['checks']['5_long']['bindbench_nll']={f'{a_}-{b_}':float(ns[a_:b_].mean()) for a_,b_ in rng[:-1]+[(65536,len(ns))]};R['checks']['5_long']['bindbench_finite']=bool(np.isfinite(ns).all())
    log(f'CHECK5 long stream: DCLM NLL per range {R["checks"]["5_long"]["dclm_nll"]}; finite {R["checks"]["5_long"]["finite"]}; 128K forward {R["checks"]["5_long"]["sec_128k"]:.1f}s; W1 norms {R["checks"]["5_long"]["norms"]}; BindBench NLL {R["checks"]["5_long"]["bindbench_nll"]}')
    assert R['checks']['5_long']['finite'] and R['checks']['5_long']['bindbench_finite']
    R['checks_s']=time.monotonic()-T0;R['peak_mem_gb']=float(jax.devices()[0].memory_stats().get('peak_bytes_in_use',0))/2**30;json.dump(R,open(out/'tttlin_smoke_checks.json','w'))
    a.expo='1,8,32,128';a.bg='512,2048,8192';a.streams='u12';run(a,RN)
    log(f'TTTLIN SMOKE PASSED (checks {R["checks_s"]:.0f}s, peak memory {R["peak_mem_gb"]:.1f} GiB)')
def selftest():
    """CPU, tiny random TTT-Linear (2 layers, width 64, 4 heads, the official modules): (1) the patched ttt returns the final carry; (2) mask stop: the state after P does not depend on later tokens and equals the state of a run cut at P; (3) ttt_lr_mult 0 leaves the state = the initial params; (4) a row scored with patched params + lr 0: final carry == patched state"""
    mc=dict(CONFIGS['1b-TTT']);mc.update(num_hidden_layers=2,hidden_size=64,num_attention_heads=4,intermediate_size=128,vocab_size=300,max_sequence_length=256);cfg=ModelConfig(**mc)
    for k in ('remat_block','remat_attention','remat_mlp','remat_conv'):
        if hasattr(cfg,k):setattr(cfg,k,'')
    model=CausalLM(cfg);ids=jnp.asarray(np.random.default_rng(0).integers(3,300,(1,256)),jnp.int32);params=model.init(jax.random.PRNGKey(0),ids)
    params={'params':jax.tree_util.tree_map(lambda x:x+0.0,params['params'])}
    keys=layer_keys(params)
    def st(p,x,mask):
        _,inter=model.apply(p,x,ttt_lr_mult=mask.reshape(1,1,-1,1,1),mutable=['intermediates'],method=lambda m,x_,ttt_lr_mult:m.model(x_,jnp.ones_like(x_),jnp.arange(x_.shape[1])[None],ttt_lr_mult));return finals(inter['intermediates'],keys)
    full=st(params,ids,jnp.ones(16));m=(jnp.arange(16)<8).astype(jnp.float32);a_=st(params,ids,m);ids2=ids.at[0,128:].set(5);b_=st(params,ids2,m)
    import copy as _c;c2=_c.deepcopy(cfg);c2.max_sequence_length=128;m2=CausalLM(c2)
    _,i2=m2.apply(params,ids[:,:128],ttt_lr_mult=jnp.ones((1,1,8,1,1)),mutable=['intermediates'],method=lambda m,x_,ttt_lr_mult:m.model(x_,jnp.ones_like(x_),jnp.arange(x_.shape[1])[None],ttt_lr_mult));cut=finals(i2['intermediates'],keys)
    d1=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(a_,b_));d2=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(a_,cut));d3=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(full,a_))
    z=st(params,ids,jnp.zeros(16));w0=[params['params']['model']['h'][k]['seq_modeling_block']['ttt_dense_0'] for k in keys];d4=max(float(jnp.abs(x['W1']-w).max()) for x,w in zip(z,w0))
    pp=patched(params,a_,keys);zz=st(pp,ids,jnp.zeros(16));d5=max(float(jnp.abs(x['W1']-y['W1']).max()) for x,y in zip(zz,a_))
    print(f'mask stop: state(P=128) vs later tokens changed {d1:.2e}, vs a run cut at 128 {d2:.2e} (cut differs only by conv/causal tails = 0 expected), vs full stream {d3:.2e} (must be > 0); lr 0: state - W0 {d4:.2e}; patched + lr 0: carry - patched state {d5:.2e}',flush=True)
    assert d1<1e-5 and d2<1e-5 and d3>1e-6 and d4==0.0 and d5==0.0
    print('e63_tttjax_bind selftest ok (tiny random TTT-Linear on CPU, official modules + the final-carry patch)',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='selftest':selftest();sys.exit(0)
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--data');ap.add_argument('--out');ap.add_argument('--seed',type=int,default=231);ap.add_argument('--expo',default='1,2,4,8,16,32,64,128');ap.add_argument('--bg',default='512,2048,8192');ap.add_argument('--streams',default='u12,factonly');a=ap.parse_args()
    smoke(a) if a.mode=='smoke' else run(a)
