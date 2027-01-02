"""E2-TTT NIAH-environment check, DATA (Hans 2027-01-02 15:35 KST "NIAH 환경 축소판": reproduce the reported RULER S-NIAH performance with the official code, then put 2 person-place facts in the needle slot of the same environment and evaluate Exact / paraphrase / R1; lengths 512 / 2K / 8K / 16K, place swap kept, one depth; CPU; run with /home/solhnsol/workspace/ext/.venv-ruler; NEW file; implementation thread 01/02).
PART A (reproduction data): the OFFICIAL RULER generator of the E2-TTT repository (E2-TTT/lm-evaluation-harness/lm_eval/tasks/ruler/prepare_niah.py generate_samples / get_haystack, imported unchanged) with the niah_single_1 (haystack 'repeat', key words, value numbers) and niah_single_2 (haystack 'essay') settings of niah_utils.py and its TEMPLATE, tokenizer = the E2-TTT checkpoint tokenizer; seeds and everything else as the repo (random_seed 42, tokens_to_generate 128); num_samples 100 per length (reduced from 500; the first 100 of the official sequence); prompt = input + ' ' + gen_prefix (lm-eval joins the generation prefix with the target delimiter ' '), BOS added (the tokenizer default).
PART B (relation needles): the same niah_single_1 environment (haystack 'repeat', the same TEMPLATE header with type_needle_v = 'facts'), the needle slot holding the 2 fact sentences of a low-repetition pair (experiments/exp15_lowrep/data: the chunk-0 name-first training sentence of person A and of person B, bank frames300, same occupation; orig and place-swapped), inserted together at depth 50 % of the haystack sentences (A first iff pair even); haystack count chosen as RULER does (largest number of haystack sentences with prompt tokens + 128 <= L); the question rows follow the context: '\\n' + prefix (Exact = the needle sentence cut before the place; PN = the 4 low-repetition PN frames; R1 = the 3 QFRAMES) + ' ' + candidate (the 16 low-repetition candidates: 2 exposed + 14 never). Per prompt: token ids, needle token span, tokens from the needle end to the context end.
  python e72_niah_gen.py --out DIR [--lengths 512,2048,8192,16384] [--n 100]"""
import sys,os,json,re,glob,argparse,random
from pathlib import Path
RULER=Path('/home/solhnsol/workspace/ext/E2-TTT/lm-evaluation-harness/lm_eval/tasks/ruler');ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(RULER))
def tokenizer():
    from transformers import AutoTokenizer
    snap=sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--zeyun-zhong--e2-ttt-mlp-1.3B-15B/snapshots/*')))[0]
    return AutoTokenizer.from_pretrained(snap),snap
def template():
    src=(RULER/'niah_utils.py').read_text();m=re.search(r'TEMPLATE = """(.*?)"""',src,re.S);return m.group(1).encode().decode('unicode_escape') if '\\n' in m.group(1) else m.group(1)
def part_a(tok,out,lengths,n):
    import prepare_niah as PN
    T=template();res={}
    for task,hay in (('niah_single_1','repeat'),('niah_single_2','essay')):
        for L in lengths:
            S=PN.generate_samples(PN.get_haystack(type_haystack=hay),max_seq_length=L,template=T,type_haystack=hay,type_needle_k='words',type_needle_v='numbers',num_samples=n,TOKENIZER=tok)
            rows=[]
            for s in S:
                prompt=s['input']+' '+s['gen_prefix'];ids=tok(prompt).input_ids;rows.append(dict(index=s['index'],outputs=s['outputs'],length=s['length'],max_length=s['max_length'],prompt=prompt,ids=ids))
            res[f'{task}_{L}']=rows;print(task,L,len(rows),'prompt tokens max',max(len(r['ids']) for r in rows),flush=True)
    json.dump(dict(template=T,note='official RULER generator, first n samples per length',tasks=res),open(out/'niah_a.json','w'))
def part_b(tok,out,lengths):
    sys.path.insert(0,str(ROOT/'scripts/exp04_what_ttt_retains'))
    bank=[l for l in (ROOT/'scripts/exp04_what_ttt_retains/frames300.txt').read_text().split('\n') if l]
    D=ROOT/'experiments/exp15_lowrep/data';HAY='The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.'
    T=template().replace('{type_needle_v}','facts');head,tail=T.split('{context}')
    art=lambda o:('an ' if o[0] in 'aeiou' else 'a ')+o
    QF=['Nobody could say exactly where {X} had grown up, though most guessed the town of','If you asked anyone which place {X} called home, they would name the village of','The registry listed the birthplace of {X} as the settlement of']
    PNF=['For many years {X} resided in','It is said that {X} made a home in','Records name {X}, who came from','{X} was well known to the people of']
    prompts=[]
    for f in sorted(glob.glob(str(D/'lr_s*_p*.json'))):
        m=json.load(open(f));s,p=m['seed'],m['pair'];A,B=m['A'],m['B'];occ=m['occ']
        fr={X:m['frames'][X][0] for X in (A,B)}
        for v in ('orig','swap'):
            P={A:m['PA'],B:m['PB']} if v=='orig' else {A:m['PB'],B:m['PA']}
            sent={X:bank[fr[X]].format(X=X,P=P[X],o=occ,a_o=art(occ)) for X in (A,B)}
            order=[A,B] if p%2==0 else [B,A]
            for L in lengths:
                def build(nh):
                    hs=[HAY]*nh;k=int(nh*0.5);ctx='\n'.join(hs[:k]+[sent[order[0]],sent[order[1]]]+hs[k:]);return head+ctx+'\n'
                lo,hi=1,20000
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if len(tok(build(mid)).input_ids)+128<=L:lo=mid
                    else:hi=mid-1
                text=build(lo);ids=tok(text).input_ids
                # needle span in tokens
                pre=text[:text.index(sent[order[0]])];post=text[:text.index(sent[order[1]])+len(sent[order[1]])]
                a0=len(tok(pre).input_ids);a1=len(tok(post).input_ids)
                prompts.append(dict(seed=s,pair=p,variant=v,length=L,num_haystack=lo,ids=ids,text=text,needles=[sent[order[0]],sent[order[1]]],needle_span=[a0,a1],tokens_after_needle=len(ids)-a1,needle_in_last_512=(len(ids)-a0)<=512))
        qs=[]
        for X in (A,B):
            b=bank[fr[X]];cut=b[:b.find('{P}')].rstrip();qs.append(dict(person=X,fmt='EX',frame=fr[X],prefix=cut.format(X=X,o=occ,a_o=art(occ))))
            for i,t in enumerate(PNF):qs.append(dict(person=X,fmt='PN',frame=i,prefix=t.format(X=X)))
            for i,t in enumerate(QF):qs.append(dict(person=X,fmt='R1',frame=i,prefix=t.format(X=X)))
        mine=[x for x in prompts if x['seed']==s and x['pair']==p]
        for q in qs:
            # KV ON rows continue the context text (which ends with '\n'): tokens of context + prefix [+ ' ' + candidate] beyond the context ids (joint tokenisation, checked prefix-stable on one prompt per length)
            for x in [y for y in mine if y['variant']=='orig']:
                c=x['ids'];pi=tok(x['text']+q['prefix']).input_ids;assert pi[:len(c)]==c,('context not prefix-stable',q['prefix'],x['length']);pid=pi[len(c):]
                cid=[]
                for cand in m['cands']:
                    fi=tok(x['text']+q['prefix']+' '+cand).input_ids;assert fi[:len(pi)]==pi,('prefix not stable',q['prefix'],cand);cid.append(fi[len(pi):])
                if 'prefix_ids' in q:assert q['prefix_ids']==pid and q['cand_ids']==cid,('row tokens depend on the length',q['prefix'])
                q['prefix_ids']=pid;q['cand_ids']=cid
            # KV OFF rows: BOS + prefix + ' ' + candidate (fresh rows)
            pp=tok(q['prefix']).input_ids;q['off_prefix_ids']=pp;q['off_rows']=[]
            for cand in m['cands']:
                fi=tok(q['prefix']+' '+cand).input_ids;assert fi[:len(pp)]==pp;q['off_rows'].append(fi)
        json.dump(dict(seed=s,pair=p,A=A,B=B,PA=m['PA'],PB=m['PB'],occ=occ,cands=m['cands'],queries=qs),open(out/f'niah_b_q_s{s}_p{p}.json','w'))
    json.dump(dict(template_head=head,prompts=prompts),open(out/'niah_b_prompts.json','w'))
    import collections
    print('B prompts',len(prompts),'by length',dict(collections.Counter(x['length'] for x in prompts)),'needle in last 512',dict(collections.Counter((x['length'],x['needle_in_last_512']) for x in prompts)),'max tokens',max(len(x['ids']) for x in prompts),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--lengths',default='512,2048,8192,16384');ap.add_argument('--n',type=int,default=100);ap.add_argument('--parts',default='a,b');a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);tok,snap=tokenizer();L=[int(x) for x in a.lengths.split(',')]
    print('tokenizer',snap,'bos',tok.bos_token,flush=True)
    if 'b' in a.parts:part_b(tok,out,L)
    if 'a' in a.parts:part_a(tok,out,L,a.n)
if __name__=='__main__':main()
