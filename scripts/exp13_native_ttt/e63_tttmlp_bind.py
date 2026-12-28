"""Native-TTT BindBench on the OFFICIAL TTT-MLP 1.3B Pile 8K (Test-Time-Training/ttt-mlp-1.3b-pile-8k streaming_train_state + official ttt-lm-jax code, unchanged) (job 1415 smoke / 1416 main; Hans 12/28 KST "진행해봐" to the TTT-MLP proposal; GPU; env /home/solhnsol/workspace/ext/.venv-tttjax; NEW file; implementation thread 12/28; EXPLORATORY).
= e63_tttjax_bind.py (used by job 1412, file unchanged) imported as a module, with the TTT-Linear specific parts generalised in THIS process: the checkpoint id; the inner state = the official ttt_params tuple, TTTLinear (W1, b1) or TTTMLP (W1, W2, b1, b2) (params ttt_dense_0, ttt_dense_1, ttt_bias_0, ttt_bias_1); the final-carry readout, the patched-parameter read and the norm log use all inner tensors. The model type comes from the checkpoint's metadata.pkl (seq_modeling_block = ttt_mlp). Data = the TTT-Linear data files (same official Llama-2 tokenizer). Output files are named tttmlp_*.
  python3 e63_tttmlp_bind.py smoke|run|selftest --data D --out O [--seed 231] [...]"""
import sys,os,pathlib,shutil
HERE=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import e63_tttjax_bind as T
import jax,jax.numpy as jnp,numpy as np
T.MID='models--Test-Time-Training--ttt-mlp-1.3b-pile-8k'
NAMES={2:(('W1','ttt_dense_0'),('b1','ttt_bias_0')),4:(('W1','ttt_dense_0'),('W2','ttt_dense_1'),('b1','ttt_bias_0'),('b2','ttt_bias_1'))}
def finals(inter,keys):
    out=[]
    for k in keys:
        f=inter['model']['h'][k]['seq_modeling_block']['ttt_final'][0];out.append({nm:f[i][0] for i,(nm,_) in enumerate(NAMES[len(f)])})
    return out
def patched(params,state,keys):
    if state is None:return params
    p=params;h=dict(p['params']['model']['h'])
    for k,st in zip(keys,state):
        blk=dict(h[k]);sm=dict(blk['seq_modeling_block'])
        for nm,pn in NAMES[len(st)]:sm[pn]=st[nm].astype(sm[pn].dtype)
        blk['seq_modeling_block']=sm;h[k]=blk
    m_=dict(p['params']['model']);m_['h']=h;pp=dict(p['params']);pp['model']=m_;return {'params':pp}
def wnorm(st):
    names=[n for n in ('W1','W2','b1','b2') if n in st[0]];d={n:float(np.mean([float(jnp.linalg.norm(x[n])) for x in st])) for n in names};d['finite']=bool(all(bool(jnp.isfinite(x[n]).all()) for x in st for n in names));return d
T.finals=finals;T.patched=patched;T.wnorm=wnorm
_orig_run=T.run
def state0(RN):
    return [{nm:RN.params['params']['model']['h'][k]['seq_modeling_block'][pn] for nm,pn in (NAMES[4] if 'ttt_dense_1' in RN.params['params']['model']['h'][k]['seq_modeling_block'] else NAMES[2])} for k in RN.keys]
def rename(out):
    for f in os.listdir(out):
        if f.startswith('tttlin_') and not os.path.exists(os.path.join(out,'tttmlp_'+f[7:])):os.replace(os.path.join(out,f),os.path.join(out,'tttmlp_'+f[7:]))
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('mode');ap.add_argument('--data');ap.add_argument('--out');ap.add_argument('--seed',type=int,default=231);ap.add_argument('--expo',default='1,2,4,8,16,32,64,128');ap.add_argument('--bg',default='512,2048,8192');ap.add_argument('--streams',default='u12,factonly');a=ap.parse_args()
    if a.mode=='selftest':
        # tiny random TTT-MLP (official modules) on CPU: mask stop, lr 0, patched carry, all 4 inner tensors
        from ttt.models.model import ModelConfig,CausalLM,CONFIGS
        mc=dict(CONFIGS['1b-TTT']);mc.update(seq_modeling_block='ttt_mlp',num_hidden_layers=2,hidden_size=64,num_attention_heads=4,intermediate_size=128,vocab_size=300,max_sequence_length=256);cfg=ModelConfig(**mc)
        for k in ('remat_block','remat_attention','remat_mlp','remat_conv'):
            if hasattr(cfg,k):setattr(cfg,k,'')
        model=CausalLM(cfg);ids=jnp.asarray(np.random.default_rng(0).integers(3,300,(1,256)),jnp.int32);params=model.init(jax.random.PRNGKey(0),ids);params={'params':params['params']};keys=T.layer_keys(params)
        def st(p,x,mask):
            _,inter=model.apply(p,x,ttt_lr_mult=mask.reshape(1,1,-1,1,1),mutable=['intermediates'],method=lambda m,x_,ttt_lr_mult:m.model(x_,jnp.ones_like(x_),jnp.arange(x_.shape[1])[None],ttt_lr_mult));return finals(inter['intermediates'],keys)
        m=(jnp.arange(16)<8).astype(jnp.float32);A=st(params,ids,m);B=st(params,ids.at[0,128:].set(5),m);F=st(params,ids,jnp.ones(16));Z=st(params,ids,jnp.zeros(16))
        mx=lambda X,Y:max(float(jnp.abs(x[n]-y[n]).max()) for x,y in zip(X,Y) for n in x)
        P0=[{nm:params['params']['model']['h'][k]['seq_modeling_block'][pn] for nm,pn in NAMES[4]} for k in keys];ZZ=st(patched(params,A,keys),ids,jnp.zeros(16))
        d1,d2,d3,d4=mx(A,B),mx(A,F),mx(Z,P0),mx(ZZ,A);print(f'TTT-MLP tiny: inner tensors {sorted(A[0])}; mask stop vs later tokens {d1:.2e}; vs full stream {d2:.2e} (>0); lr 0 vs W0 {d3:.2e}; patched + lr 0 carry vs patched {d4:.2e}',flush=True)
        assert sorted(A[0])==['W1','W2','b1','b2'] and d1<1e-5 and d2>1e-6 and d3==0.0 and d4==0.0;print('e63_tttmlp_bind selftest ok',flush=True);sys.exit(0)
    if a.mode=='smoke':T.smoke(a)
    else:T.run(a)
    rename(a.out)
