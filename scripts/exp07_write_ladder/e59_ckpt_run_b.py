"""e59_ckpt_run.py + per-checkpoint model overrides read from the checkpoint itself (job 1400c; 12/25; NEW file, e59_ckpt_run.py is used by queued job 1401 and stays UNCHANGED).
Job 1400b failed at the restore: the official 1B Books 8K checkpoint has feed_forward intermediate size 4224 (w1 [24, 2048, 4224], prime [6, 2048, 4224]) while e2e/configs/experiment/1b/extension/ext-1b-e2e-32K.yaml says 4352. This wrapper sets model.intermediate_size from the checkpoint's own array metadata (feed_forward.w1 shape) for every checkpoint and asserts layers / hidden / suffix_len against it (3B 128K / 8K / DCLM: 5632 = config; 125M: 1664 = config; 1B: 4224 != 4352 -> overridden).
  python3 e59_ckpt_run_b.py --ckpt 1b_books_8k [--info] -- SCRIPT.py ARGS...  |  --selftest (CPU: metadata of every checkpoint vs the composed config)"""
import os,sys,json,glob,runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(HERE))
import e59_ckpt_run as B
def ckpt_shapes(d):
    f=sorted(glob.glob(str(ROOT/'checkpoints'/d/'*'/'model_weights'/'array_metadatas'/'*')))[0];am=json.load(open(f));am=am.get('array_metadatas',am);out={}
    for x in am:
        a=x.get('array_metadata',x);p=a.get('param_name');sh=a.get('shape') or a.get('write_shape')
        if p and p.endswith('blocks.feed_forward.w1.weight'):out['ff']=sh
        if p and p.endswith('feed_forward_prime.w1.weight'):out['prime']=sh
    return out
def install(name,need_weights=True):
    c3=B.install(name,need_weights);d,exp=B.CKPTS[name];sh=ckpt_shapes(d);inner=c3.compose_3b_128k_config
    def comp():
        cfg=inner();m=cfg.model;L,H,F=sh['ff'];assert int(m.num_hidden_layers)==L and int(m.hidden_size)==H and int(m.suffix_len)==sh['prime'][0] and sh['prime'][1:]==[H,F],('checkpoint / config mismatch beyond the FFN size',name,sh)
        if int(m.intermediate_size)!=F:print(f'e59_ckpt_run_b: {name}: model.intermediate_size {m.intermediate_size} -> {F} (checkpoint feed_forward.w1 {sh["ff"]})',flush=True);m.intermediate_size=F
        return cfg
    comp._e59ckpt=getattr(inner,'_e59ckpt',inner);c3.compose_3b_128k_config=comp;return c3
def selftest():
    for nm,(d,exp) in B.CKPTS.items():
        if not (ROOT/'checkpoints'/d).is_dir():print(nm,'not on the server');continue
        c3=install(nm);cfg=c3.compose_3b_128k_config();print(f'{nm:14s} checkpoint {ckpt_shapes(d)} -> config layers {cfg.model.num_hidden_layers} hidden {cfg.model.hidden_size} ffn {cfg.model.intermediate_size} suffix {cfg.model.suffix_len}',flush=True)
    print('e59_ckpt_run_b selftest ok',flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if '--selftest' in a:selftest();sys.exit(0)
    i=a.index('--');opts=a[:i];rest=a[i+1:];name=opts[opts.index('--ckpt')+1];install(name)
    if '--info' in opts:
        import core,jax
        rt=core.Runtime();print('E59_CKPT',name,'suffix_len',int(rt.cfg.model.suffix_len),'hidden',int(rt.cfg.model.hidden_size),'layers',int(rt.cfg.model.num_hidden_layers),'ffn',int(rt.cfg.model.intermediate_size),'inner params',sum(x.size for x in jax.tree.leaves(rt.base.inner_parameters())),flush=True);sys.exit(0)
    script=str(HERE/rest[0]);sys.argv=[script]+rest[1:];print('e59_ckpt_run_b: checkpoint',name,B.CKPTS[name],'->',rest[0],flush=True)
    runpy.run_path(script,run_name='__main__')
