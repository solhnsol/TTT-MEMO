"""Qwen3-4B re-open contrast RS - RO (jobs 1397 'qwen_reopen_u12' and 1398 'qwen_reopen_fq'; coordinator 12/21 for Hans's 12/22 seminar table: the 1370-type reopen RS - RO at e64 for Qwen x U12 and Qwen x FQA; GPU; NEW file, e59_qwen_grid.py / fq_qwen.py and every other file UNCHANGED; implementation thread 12/21; descriptive, no threshold).
The E2E job 1370 arms RS / RO (e59_early1.py, L2b condition) carried over to the 1379 Qwen grid (e59_qwen_grid.py loaded from its source with textual changes; on FQ through fq_qwen.install / fq_qwen.load_grid):
  carried window = the CLEAN chain C of the grid (= the D record of P1d: no row sees a fact-sentence key of an earlier or its own chunk, a sentence's rows keep their own sentence; recorded with the weights at the start of the chunk, as for V3F); the natural chain is not built;
  write forward of chunk k over chain C with the mask M (E2E coordinates [CH, WIN + CH], the window limit 'key distance < 8192' inside): every row = the clean rule (cleanM = natM & keep_clean); the rows of each READ-fact sentence (fact < 16, from the token before the sentence to its end) see, inside the current chunk, only their own span (L2b: isolated sentences), in the window only background keys (C0) PLUS one earlier sentence per window chunk c: RS = the fact's own sentence of chunk c, RO = read fact (f + 1 + c mod 15) mod 16 (E2E reopen_cols rule);
  loss = token mean of the NTP loss over the read-fact sentence positions (position i predicts token i + 1 of a read-fact sentence: i in [a - 1, b - 1)), as e59_early1 L1;
  step = the Qwen fixed-norm step of the grid (Fixed.step, --step-norm 0.30426), fullmlp last 9 of 36 layers, masks in all 36 layers.
64 chunks, R1 ('sqs' = BOS + SQuAD 8192, also 'out' / 'nv7') 16 x 16 at 8 / 16 / 32 / 48 / 64, W0 R1 at the same points, no extras, no saved weights (--no-extras --no-save). MAIN = e64 R1 matched binding RS - RO (e59_qwen_reopen_analyze.py; E2E x U12 1370: -1.732 [-2.011, -1.453] 8/8).
Differences to E2E that cannot be removed: those of 1379 (fixed-norm step, 36 layers, BOS, tokenizer, rows one by one) and no suffix-state chain (Qwen has no frozen-prefix / fast-suffix split: the carried window is the clean K,V record of every layer).
  python3 e59_qwen_reopen.py --world u12|fq --world-seed 231 --cell u12_k32|fq <1379 COMMON> --arms RS,RO --max-chunks 64 --reads 8,16,32,48,64 --no-extras --no-save --out O | --selftest"""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
import numpy as np
CH=1024;NW=8;WIN=NW*CH;NREAD=16
def read_blocks(chunk):
    """(fact, a0, b) of the read-fact sentences: a0 = the token before the sentence (or 0), b = the sentence end"""
    return sorted((int(x['fact']),max(int(x['start'])-1,0),int(x['end'])) for x in chunk['sents'] if int(x['fact'])<NREAD)
def reopen_cols(chunks,k,f,kind):
    """window columns (E2E coordinates) of one sentence per earlier window chunk c: RS = fact f's own sentence, RO = read fact (f + 1 + (c mod 15)) mod 16 (e59_early1.reopen_cols rule)"""
    cols=[]
    for c in range(max(0,k-NW),k):
        g=f if kind=='RS' else (f+1+(c%15))%NREAD;off=(c-k+NW)*CH
        sp=[(int(x['start']),int(x['end'])) for x in chunks[c]['sents'] if int(x['fact'])==g];assert len(sp)==1,(c,g);cols.append(off+np.arange(*sp[0]))
    return np.concatenate(cols) if cols else np.zeros(0,np.int64)
def reopen_mask(chunks,k,natM,cleanM,kind):
    """bool [CH, WIN + CH]: cleanM for every row; read-fact sentence rows: own span only in the current chunk, background (cleanM) + re-opened sentences in the window"""
    M=np.array(cleanM,bool,copy=True);natM=np.asarray(natM,bool)
    for f,a0,b in read_blocks(chunks[k]):
        own=np.zeros(CH,bool);own[a0:b]=True;M[a0:b,WIN:]=natM[a0:b,WIN:]&own[None,:]
        M[a0:b,:WIN]=cleanM[a0:b,:WIN];cols=reopen_cols(chunks,k,f,kind)
        if len(cols):M[a0:b][:,cols]=natM[a0:b][:,cols]
    return M
def loss_rows(chunk):
    m=np.zeros(CH,bool)
    for f,a0,b in read_blocks(chunk):m[a0:b-1]=True
    return m
PATCHES=(("GARMS=('NAT','V2F','V3F','ISO1')","GARMS=('NAT','V2F','V3F','ISO1','RS','RO')"),
         ("            _,kvN,posN=W.single(ids_c,kk,'N',natM)\n","            if arm not in ('RS','RO'):_,kvN,posN=W.single(ids_c,kk,'N',natM)\n"),
         ("        if arm=='NAT':\n            def lf():",
          "        if arm in ('RS','RO'):\n"
          "            M_=_REOPEN_MASK(chunk_meta,kk,natM,cleanM,arm);lp=torch.from_numpy(_REOPEN_LOSS(chunk_meta[kk])[:nt_]).to(dev);_REOPEN_LOG.append(dict(k=k,arm=arm,n_loss=int(lp.sum()),n_keep=int(M_.sum())))\n"
          "            def lf():\n"
          "                nl=nll_rows(W.single(ids_c,kk,'C',M_)[0],tgt);box['nl']=nl.detach();box['all']=float(nl.mean().detach());return nl[lp].mean()\n"
          "            rec=fix.step(lf,a.lr,a.scale,a.clip);nlN=box['nl'];nlW=nlN\n"
          "        elif arm=='NAT':\n            def lf():"),
         ("        W.push_to('N',kvN,posN)\n","        if arm not in ('RS','RO'):W.push_to('N',kvN,posN)\n"))
def grid_globals(world):
    if world=='fq':
        import fq_qwen as FQ
        FQ.install();src=FQ.load_grid()
    else:src=open(HERE/'e59_qwen_grid.py').read()
    for old,new in PATCHES:assert src.count(old)==1,('e59_qwen_grid.py changed: patch point gone',old[:60]);src=src.replace(old,new)
    g={'__name__':f'e59_qwen_grid_reopen_{world}','__file__':str(HERE/'e59_qwen_grid.py'),'_REOPEN_MASK':reopen_mask,'_REOPEN_LOSS':loss_rows,'_REOPEN_LOG':[]};exec(compile(src,str(HERE/'e59_qwen_grid.py'),'exec'),g);return g
def selftest():
    """(1) mask, brute force on synthetic chunks; (2) tiny Qwen-shaped model on CPU, U12 world 231 and FQ world 211, 3 chunks, arms RS / RO / V3F: fixed-norm steps, chunk 0 (no window) RS = RO exactly, chunk 1 RS != RO, loss rows = read-fact sentence rows"""
    import e59_grid as GR,tempfile,torch,math
    ch=[{'sents':[dict(fact=f,start=40*f+10,end=40*f+30) for f in range(20)]} for _ in range(12)]
    for k in (0,1,9):
        natM=GR.nat_mask(k);cleanM=natM&GR.keep_clean(ch,k)
        for kind in ('RS','RO'):
            M=reopen_mask(ch,k,natM,cleanM,kind);assert not (M&~natM).any(),'nothing outside the natural mask'
            for f in range(20):
                a,b=40*f+10,40*f+30;a0=a-1
                if f>=NREAD:assert (M[a0:b]==cleanM[a0:b]).all();continue
                cur=M[a0:b,WIN:];assert not cur[:,:a0].any() and not cur[:,b:].any() and all(cur[i-a0,a0:i+1].all() for i in range(a0,b)),'own span only, causal'
                exp=np.zeros(WIN,bool)
                for c in range(max(0,k-NW),k):
                    g=f if kind=='RS' else (f+1+(c%15))%NREAD;off=(c-k+NW)*CH;exp[off+40*g+10:off+40*g+30]=True
                for i in range(a0,b):
                    w_=M[i,:WIN];assert (w_==(natM[i,:WIN]&(cleanM[i,:WIN]|exp))).all(),('window row',k,f,kind)
            assert (loss_rows(ch[k])==np.isin(np.arange(CH),[i for f in range(NREAD) for i in range(40*f+9,40*f+29)])).all()
    print('reopen mask brute-force check ok',flush=True)
    for world,seed,cell in (('u12',231,'u12_k32'),('fq',211,'fq')):
        g=grid_globals(world);td=Path(tempfile.mkdtemp());sys.argv=[sys.argv[0]]
        base=['--tiny','--device','cpu','--max-chunks','3','--chunk','1024','--reads','1,3','--tail-len','256','--readout-batch','16','--threads','8','--lora-layers','99','--world-seed',str(seed),'--cell',cell,'--lr','1e-2','--rerun','--step-norm','0.25','--window-chunks','8','--no-save','--no-extras']
        a=g['parser']().parse_args(base+['--out',str(td),'--arms','RS,RO,V3F']);torch.manual_seed(0);g['run'](a)
        R={x:json.load(open(td/f'e59qg_{x}_s{seed}.json')) for x in ('RS','RO','V3F')}
        for x in ('RS','RO'):
            s=R[x]['steps'];assert len(s)==3 and all(abs(e['applied_norm']-0.25)<=1e-4 and math.isfinite(e['ce']) for e in s) and np.asarray(R[x]['reads']['3']['sqs']).shape==(16,16),x
        assert abs(R['RS']['steps'][0]['grad_norm']-R['RO']['steps'][0]['grad_norm'])<=1e-6*R['RS']['steps'][0]['grad_norm'] and abs(R['RS']['steps'][0]['ce']-R['RO']['steps'][0]['ce'])<1e-6,'chunk 0 has no window: RS = RO'
        assert abs(R['RS']['steps'][1]['grad_norm']-R['RO']['steps'][1]['grad_norm'])>1e-6*R['RS']['steps'][1]['grad_norm'],'chunk 1: RS and RO see different earlier sentences'
        assert abs(R['RS']['steps'][0]['grad_norm']-R['V3F']['steps'][0]['grad_norm'])>1e-6,'RS / RO is not the V3F write'
        L=g['_REOPEN_LOG'];import e59_grid as _;assert all(r['n_loss']>0 for r in L) and len(L)==6
        print(f'{world} world {seed}: RS / RO 3 chunks, fixed-norm steps, chunk 0 RS = RO, chunk 1 RS != RO, loss rows per chunk {[r["n_loss"] for r in L[:3]]}',flush=True)
    print('e59_qwen_reopen selftest ok',flush=True)
def main():
    if '--selftest' in sys.argv:return selftest()
    world=sys.argv[sys.argv.index('--world')+1];i=sys.argv.index('--world');del sys.argv[i:i+2]
    import torch
    g=grid_globals(world);a=g['parser']().parse_args();assert set(a.arms.split(','))<={'RS','RO'} and a.no_extras,'RS / RO only, with --no-extras'
    print('e59_qwen_reopen:',world,'seed',a.world_seed,'arms',a.arms,flush=True);torch.manual_seed(0);g['run'](a)
    json.dump(g['_REOPEN_LOG'],open(Path(a.out)/f'reopen_log_s{a.world_seed}.json','w'))
if __name__=='__main__':main()
