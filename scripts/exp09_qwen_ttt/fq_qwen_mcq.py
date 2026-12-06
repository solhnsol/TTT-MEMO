"""Original-paper 4-way MCQ and answer NLL on saved Qwen FQ weights (part of job 1381 'fq_qwen'; GPU; READ ONLY; NEW file; implementation thread 12/06; E59 [S0605-FQGRID-R4]). Same items and scoring rule as the E2E reader scripts/exp07_write_ladder/fq_mcq_read.py (lm-eval multiple_choice: context = input.rstrip(), continuation = '  ' + choice, acc = argmax summed log p, acc_norm = argmax summed log p / choice characters; answer NLL of ' ' + gold after the question). Two framings:
  plain  the row after a one-token document start (Qwen3 has no BOS: '<|endoftext|>' is used as the start token, as the R1 'sqs' context starts with the model's BOS id when it has one);
  sq8    after the R1 'sqs' context (BOS + SQuAD 8192, world_text.neutral_tail), as every Qwen R1 read (readout.score_rows with the 1367b hook: key distance < 8192, BOS always visible).
Weights: W0 and states/final_<arm>_s<seed>.pt of the 1381 run (--arms). Output fq_mcq_qwen_s<seed>.json (raw ll per row, acc / acc_norm per main item, answer NLL per fact; summarize() of fq_mcq_read).
  python3 fq_qwen_mcq.py --world-seed 211 --cell fq --fast fullmlp --readout-dtype fp32 --states O/states --arms NAT,V2F,V3F,ISO1 --out O/mcq | --selftest"""
import sys,os,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
MCQ=ROOT/'experiments/exp07_write_ladder/fq/worlds_web/mcq4_items.json'
INV={211+i:201+i for i in range(8)}
def build_rows(tok,items,facts):
    """rows in readout.score_rows format (ids, (a, b)): ids = tok(context + continuation), the continuation tokens a..b-1 are scored"""
    R=[];meta=[];enc=lambda s:tok.encode(s,add_special_tokens=False).ids
    def row(ctx,cont):
        c=enc(ctx);wh=enc(ctx+cont);assert wh[:len(c)]==c and len(wh)>len(c),(ctx,cont);return (wh,(len(c),len(wh)))
    for it in items:
        for q in [it['main']]+it['extra']:
            ctx=q['input'].rstrip();ws=q['input'][len(ctx):]
            for j,ch in enumerate(q['choices']):R.append(row(ctx,ws+' '+ch));meta.append(dict(kind='mc',fact=it['fact'],qid=q['qid'],main=q is it['main'],choice=j,target=q['target_idx'],nchar=len(ch)))
    for f in facts:R.append(row(f['X'],' '+f['P']));meta.append(dict(kind='nll',fact=f['id']))
    return R,meta
def main():
    if '--selftest' in sys.argv:return selftest()
    import torch,fq_qwen as FQ,fq_e2e as FE,fq_mcq_read as MR
    FQ.install();import e59_qwen_ladder as QL2;E=QL2.install();QL2.OPT.update(slide_read=False,slide_write=False,nv7=True,sqs=True);ap=E.parser();ap.add_argument('--states');ap.add_argument('--slide-write',type=int,default=1);ap.add_argument('--mcq',default=str(MCQ));a=ap.parse_args()
    import qwen_runtime as QR,readout as RO,world_text as WT,fq_world as FW
    from tokenizers import Tokenizer
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);dev,mdir,tok,bos,model,lcfg=E.QL.build(a);seed=a.world_seed;tf=QR.tokenizer_file(mdir)
    w=FW.load_world(FQ.WDIR/f'fq_{INV[seed]}_cap3_VAR_w0.json');gw=FE.to_gen_world_web(w,Tokenizer.from_file(str(tf)))
    items=json.load(open(a.mcq))['worlds'][str(INV[seed])];R,meta=build_rows(tok,items,gw['facts']);pad=tok.token_to_id('<|endoftext|>')
    start=[bos if bos is not None else pad];sq8=list(WT.neutral_tail(tok,bos,8192)[0]);assert len(sq8)==8192
    rd={'bf16':None,'fp32':torch.float32}[a.readout_dtype];init=QR.lora_state(model)
    def score():
        res={};was=model.training;model.eval();orig=None
        if rd is not None:orig=next(p.dtype for n,p in model.named_parameters() if not QR.is_lora(n));QR.cast_base_(model,rd)
        try:
            with torch.no_grad():
                for nm,ctx in (('plain',start),('sq8',sq8)):
                    kv,L=RO.encode_context(model,ctx,dev);res[nm]=[float(x) for x in np.asarray(RO.score_rows(model,kv,L,R,dev,a.readout_batch,pad)).reshape(-1)];del kv
        finally:
            if orig is not None:QR.cast_base_(model,orig)
            model.train(was)
        return res
    RES=dict(seed=seed,meta=meta,mcq_file=str(a.mcq),scoring='lm-eval multiple_choice; plain = after one start token (Qwen3 has no BOS: <|endoftext|>), sq8 = after the R1 sqs context',weights={},summary={},args=vars(a))
    for arm in ['W0']+[x for x in a.arms.split(',') if x]:
        t0=time.monotonic()
        if arm=='W0':QR.load_lora_state_(model,init)
        else:QR.load_lora_state_(model,torch.load(Path(a.states)/f'final_{arm}_s{seed}.pt',map_location='cpu'))
        S=score();RES['weights'][arm]=S;RES['summary'][arm]={c:MR.summarize(S[c],meta) for c in S};print(f'seed {seed} {arm}: {RES["summary"][arm]} ({time.monotonic()-t0:.0f}s, {len(R)} rows)',flush=True)
        json.dump(RES,open(out/f'fq_mcq_qwen_s{seed}.json','w'))
def selftest():
    from tokenizers import Tokenizer;import glob,fq_world as FW,fq_e2e as FE
    tok=Tokenizer.from_file(sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Base/snapshots/*/tokenizer.json')))[-1]);items=json.load(open(MCQ))
    for b in range(201,209):
        gw=FE.to_gen_world_web(FW.load_world(ROOT/f'experiments/exp07_write_ladder/fq/worlds_web/qwen/fq_{b}_cap3_VAR_w0.json'),tok);R,meta=build_rows(tok,items['worlds'][str(b)],gw['facts'])
        for (ids,(a_,b_)),m in zip(R,meta):
            if m['kind']=='mc':
                q=[x for it in items['worlds'][str(b)] for x in [it['main']]+it['extra'] if x['qid']==m['qid']][0];assert tok.decode(ids[a_:b_]).strip()==q['choices'][m['choice']].strip()
    print('fq_qwen_mcq selftest ok: rows of 8 worlds, continuation tokens decode to the choice')
if __name__=='__main__':main()
