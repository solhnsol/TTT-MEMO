"""Run any exp07 script on another official TTT-E2E checkpoint (model-size / outer-loop comparison; Hans 12/24-25 KST approval; NEW file, nothing existing is edited; implementation thread 12/25).
The runtime of every exp07 script loads the config returned by core.reuse.config3b.compose_3b_128k_config() (scripts/baseline_3b/common/baseline_config.py: +experiment=3b/extension/ext-3b-e2e-128K, checkpoint.resume_checkpoint_dir=CHECKPOINT_DIR, params-only restore). This wrapper sets, in this process only, the experiment config (model size: layers / hidden / suffix_len / intermediate size), the checkpoint directory and training.seq_length = 131072 (RoPE tables cover the 128-chunk U12 stream; RoPE has no learned parameters; the 128K config already uses 131072) - the precedent is scripts/exp08_125m/run125.py (125M). Everything else (SWA 8192, mini-batch 1024, rope_theta 500000, inner SGD lr 1 / clip 1, the exp07 write / read code) is unchanged; the same Llama-3 tokenizer, so the U12 world and candidates are identical.
CKPTS (checkpoints/<name>, official configs of e2e/configs/experiment):
  3b_books_128k  3b_ttt_e2e_finetune_books_128k_3x_cc  3b/extension/ext-3b-e2e-128K   (the main checkpoint of every exp07 run)
  3b_books_8k    3b_ttt_e2e_finetune_books_8k_3x_cc    3b/extension/ext-3b-e2e-128K   (same model config as 128K: suffix_len 8, rope_theta 500000, SWA 8192)
  3b_dclm_8k     3b_ttt_e2e_pretrain_dclm_8k_3x_cc     3b/pretrain/pretrain-3b-e2e
  1b_books_8k    1b_ttt_e2e_finetune_books_8k_1x_cc    1b/extension/ext-1b-e2e-32K    (24 layers, hidden 2048, suffix_len 6)
  125m_books_8k  125m_ttt_e2e_finetune_books_8k_1x_cc  125m/extension/ext-125m-e2e-32K (suffix_len 3)
  python3 e59_ckpt_run.py --ckpt 3b_books_8k [--info] -- SCRIPT.py ARGS...      (SCRIPT relative to scripts/exp07_write_ladder)
  python3 e59_ckpt_run.py --selftest      CPU: config composition of every checkpoint (no weights loaded)"""
import os,sys,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CKPTS={'3b_books_128k':('3b_ttt_e2e_finetune_books_128k_3x_cc','3b/extension/ext-3b-e2e-128K'),'3b_books_8k':('3b_ttt_e2e_finetune_books_8k_3x_cc','3b/extension/ext-3b-e2e-128K'),
       '3b_dclm_8k':('3b_ttt_e2e_pretrain_dclm_8k_3x_cc','3b/pretrain/pretrain-3b-e2e'),'1b_books_8k':('1b_ttt_e2e_finetune_books_8k_1x_cc','1b/extension/ext-1b-e2e-32K'),'125m_books_8k':('125m_ttt_e2e_finetune_books_8k_1x_cc','125m/extension/ext-125m-e2e-32K')}
def install(name,need_weights=True):
    import core
    c3=core.reuse.config3b;d,exp=CKPTS[name];ck=ROOT/'checkpoints'/d
    if need_weights:assert ck.is_dir() and any(ck.iterdir()),('checkpoint not on the server',ck)
    c3.CHECKPOINT_DIR=ck;c3.EXPERIMENT=exp;orig=c3.compose_3b_128k_config
    if getattr(orig,'_e59ckpt',None):orig=orig._e59ckpt
    def comp():
        cfg=orig();cfg.training.seq_length=131072;return cfg
    comp._e59ckpt=orig;c3.compose_3b_128k_config=comp;os.environ['E59_CKPT']=name
    return c3
def selftest():
    for nm,(d,exp) in CKPTS.items():
        c3=install(nm,need_weights=False);cfg=c3.compose_3b_128k_config();m=cfg.model
        assert str(cfg.checkpoint.resume_checkpoint_dir).endswith(d) and int(cfg.training.seq_length)==131072 and int(m.sliding_window_size)==8192 and int(m.mini_batch_size)==1024 and int(m.rope_theta)==500000
        print(f'{nm:14s} {exp:34s} layers {m.num_hidden_layers} hidden {m.hidden_size} suffix_len {m.suffix_len} ffn {m.intermediate_size} window {m.sliding_window_size} rope {m.rope_theta} inner lr {cfg.training.optimizer_inner.lr} clip {cfg.training.optimizer_inner.clip_gradient} ilr_init {cfg.training.ilr_init} | on server: {(ROOT/"checkpoints"/d).is_dir()}',flush=True)
    print('e59_ckpt_run selftest ok (configs compose; weights not loaded)',flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if '--selftest' in a:selftest();sys.exit(0)
    i=a.index('--');opts=a[:i];rest=a[i+1:];name=opts[opts.index('--ckpt')+1]
    install(name)
    if '--info' in opts:
        import core,jax
        rt=core.Runtime();print('E59_CKPT',name,'suffix_len',int(rt.cfg.model.suffix_len),'hidden',int(rt.cfg.model.hidden_size),'layers',int(rt.cfg.model.num_hidden_layers),'inner params',sum(x.size for x in jax.tree.leaves(rt.base.inner_parameters())),flush=True);sys.exit(0)
    script=str(HERE/rest[0]);sys.argv=[script]+rest[1:];print('e59_ckpt_run: checkpoint',name,CKPTS[name],'->',rest[0],flush=True)
    runpy.run_path(script,run_name='__main__')
