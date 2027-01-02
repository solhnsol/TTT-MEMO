"""E2-TTT NIAH check, NUMERIC-NEEDLE BASELINE at the relation-needle layout (coordinator 2027-01-02 17:53 KST: a relation failure can be read as relational only against the success of the official numeric needle in the same haystack, length and position; NEW file; e72_niah_gen.py / e72_niah_run.py of the running job 1436 unchanged; implementation thread 01/02).
gen (CPU, ext/.venv-ruler): for every (seed, pair, variant, length) of niah_b_prompts.json one prompt in the OFFICIAL niah_single_1 form (the same 'repeat' haystack sentence, the official single-needle TEMPLATE, needle "One of the special magic number for {key} is: {value}." with the official key / value generators (prepare_niah.generate_random 'words' / 'numbers', seeded per prompt), inserted at depth 50 % of the haystack sentences exactly like the relation needles, haystack count = largest with prompt + 128 <= L, prompt = input + ' ' + gen_prefix, BOS).
run (GPU, ext/.venv-e2ttt2): greedy decoding <= 128 tokens from the native cache (the e72_niah_run part A procedure, imported), official string_match_all; per prompt the tokens from the needle end to the prompt end and whether the needle is inside the last 512 tokens.
  python e72b_niah_numeric_base.py gen --data D | run --data D --out O"""
import sys,os,json,re,glob,random,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;RULER=Path('/home/solhnsol/workspace/ext/E2-TTT/lm-evaluation-harness/lm_eval/tasks/ruler')
def gen(D):
    sys.path.insert(0,str(RULER));sys.path.insert(0,str(HERE))
    import prepare_niah as PN,e72_niah_gen as G
    tok,snap=G.tokenizer();T=G.template();HAY='The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.'
    T1=T.replace('Some','A').replace('are all','is').replace('are','is').replace('answers','answer');head,tail=T1.split('{context}')
    P=json.load(open(D/'niah_b_prompts.json'))['prompts'];out=[]
    for p in P:
        random.seed(f"e72b|{p['seed']}|{p['pair']}|{p['variant']}|{p['length']}");key=PN.generate_random('words');val=PN.generate_random('numbers')
        needle=f'One of the special magic number for {key} is: {val}.'.replace('magic number for','magic numbers for')
        q=tail.format(type_needle_v='number',query=key);gp=f'The special magic number for {key} mentioned in the provided text is'
        def build(nh):
            hs=[HAY]*nh;k=int(nh*0.5);ctx='\n'.join(hs[:k]+[needle]+hs[k:]);return head.format(type_needle_v='number')+ctx+q+' '+gp
        lo,hi=1,20000
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(tok(build(mid)).input_ids)+128<=p['length']:lo=mid
            else:hi=mid-1
        text=build(lo);ids=tok(text).input_ids;end=text.index(needle)+len(needle);after=len(ids)-len(tok(text[:end]).input_ids)
        out.append(dict(seed=p['seed'],pair=p['pair'],variant=p['variant'],length=p['length'],num_haystack=lo,prompt=text,ids=ids,outputs=[val],tokens_after_needle=after,needle_in_last_512=after<=512))
    json.dump(dict(note='official niah_single_1 form, needle at depth 50 % (relation-needle layout)',prompts=out),open(D/'niah_c_numeric.json','w'))
    import collections;print('numeric baseline prompts',len(out),dict(collections.Counter((x['length'],x['needle_in_last_512']) for x in out)),'example end',repr(out[0]['prompt'][-160:]))
def run(D,O):
    sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'exp13_native_ttt'))
    import e72_niah_run as R,e63_e2ttt_bind_d as B
    from tokenizers import Tokenizer
    m,snap=B.load();tk=Tokenizer.from_file(str(Path(snap)/'tokenizer.json'));P=json.load(open(D/'niah_c_numeric.json'))['prompts'];fn=O/'niah_c_results.json';res=json.load(open(fn)) if fn.exists() else {}
    for p in P:
        k=f"{p['seed']}_{p['pair']}_{p['variant']}_{p['length']}"
        if k in res:continue
        t=time.monotonic();cache,lp=R.prefill(m,p['ids']);g=[]
        for _ in range(128):
            x=int(lp.argmax())
            if x==tk.token_to_id('</s>'):break
            g.append(x);lp,cache=R.step(m,x,cache)
        pred=tk.decode(g,skip_special_tokens=True);res[k]=dict(seed=p['seed'],pair=p['pair'],variant=p['variant'],length=p['length'],outputs=p['outputs'],pred=pred,score=R.string_match_all(R.postprocess_pred([pred]),[p['outputs']]),tokens_after_needle=p['tokens_after_needle'],needle_in_last_512=p['needle_in_last_512'],n_tokens=len(p['ids']),sec=time.monotonic()-t);del cache
        json.dump(res,open(fn,'w'))
    import collections
    for L in sorted({v['length'] for v in res.values()}):
        s=[v['score'] for v in res.values() if v['length']==L];print(f'numeric baseline length {L}: acc {sum(s)/len(s):.3f} (n {len(s)})',flush=True)
if __name__=='__main__':
    D=Path(sys.argv[sys.argv.index('--data')+1])
    if sys.argv[1]=='gen':gen(D)
    else:O=Path(sys.argv[sys.argv.index('--out')+1]);O.mkdir(parents=True,exist_ok=True);run(D,O)
