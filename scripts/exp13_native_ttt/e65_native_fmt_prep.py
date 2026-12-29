"""Native-TTT evaluation-format queries (Hans 12/29 23:32 KST "Native 세 모델의 최종 노출 평가 구현을 시작해 주세요"; CPU, project .venv; NEW file; implementation thread 12/29). The SAME formats as the E2E cross read (scripts/exp14_fmtcross/e64_fmtcross.py, imported, unchanged) on the native U12 worlds of e63_native_prep.py (same generator, frame bank '300', occupations and frame plans; names / places drawn per tokenizer: e2ttt = Mistral vocabulary, tttlin = Llama-2 vocabulary, also used for TTT-MLP).
Formats per read fact (16): R1 (3 question frames, separately; own frame = the stored 1412 / 1413 / 1416 item), EX (4 name-first training sentences cut before the place), PO / PN (same-relation paraphrase WITH / WITHOUT the occupation, matched frame by frame: the 4 E2E frames + 2 frames for the two most frequent trained relation classes the E2E frames lack: origin ('came from'; trained 'X of P', 'a native of P', 'from P', 73 / 300 frames) and community ('well known to the people of'; trained 'everyone in P knew X', 'P trusted X', 67 / 300)), R1O (question frames + occupation), OCC (occupation only, no name), CF (name-occupation conflict: a PO frame with the occupation of another read fact g that is one of f's exposed wrong candidates and unique among the 32 stream facts). Every query uses the 16 candidates of the stored R1 item of the fact (gold, 11 exposed read-fact places, 4 never exposed), the same token ids.
Rows = BOS + prefix + candidate (the stored native row layout); the own-frame R1 rows are asserted to equal the stored item rows token for token.
Also per seed: same-occupation pairs (f, g read facts with the same occupation, g among f's 11 exposed candidates) = place discrimination between people with the same occupation from the stored candidate scores (d[P_f] - d[P_g] in f's queries).
  python3 e65_native_fmt_prep.py --models e2ttt,tttlin --seeds 231,232,233,234 --data D --out O | --selftest"""
import sys,json,random,pathlib,collections,re
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (ROOT/'scripts/exp14_fmtcross',ROOT/'scripts/exp09_qwen_ttt',ROOT/'scripts/exp07_write_ladder',ROOT/'scripts/exp07_write_ladder/e57',ROOT/'scripts/exp04_what_ttt_retains'):sys.path.insert(0,str(p))
import e64_fmtcross as X
NREAD=16;NEXP=12
PO=X.PO+['Records name {X}, {a_o} who came from','{X} the {o} was well known to the people of']
PN=X.PN+['Records name {X}, who came from','{X} was well known to the people of']
REL=['occupation-at + residence','residence','residence','occupation-at','origin','community']
SETS={'all':('R1','EX','PO','PN','R1O','OCC','CF')}
def queries(w,qframes,seed):
    """= e64_fmtcross.queries with the 6 PO / PN frames (copied: e64 is used by queued jobs and stays unchanged)"""
    bank=w['bank'];F={f['id']:f for f in w['facts']};out=[];occ32=collections.Counter(x['o'] for x in w['facts']);occ16={f:F[f]['o'] for f in range(NREAD)}
    for f in range(NREAD):
        x=F[f];Xn=x['X'];o=x['o'];fill=lambda t,oo=o:t.format(X=Xn,o=oo,a_o=X.art(oo))
        def add(fmt,fid,frame,oo=None,**kw):
            cut=frame[:frame.find('{P}')].rstrip() if '{P}' in frame else frame;out.append(dict(fact=f,fmt=fmt,frame=fid,frame_text=frame,prefix=fill(cut,oo or o),occ_before=('{o}' in cut or '{a_o}' in cut),**kw))
        for qi,q in enumerate(qframes):add('R1',qi,q,own=(qi==f%len(qframes)))
        for qi,q in enumerate(qframes):add('R1O',qi,q.replace('{X}','{X} the {o}'),own=(qi==f%len(qframes)))
        nf=[(app,fi) for app,fi in enumerate(x['frames']) if bank[fi].find('{X}')<bank[fi].find('{P}')];r=random.Random(f'fmtx|{seed}|{f}')
        pre=lambda fi:bank[fi][:bank[fi].find('{P}')];wo=[t for t in nf if ('{o}' in pre(t[1]) or '{a_o}' in pre(t[1]))];wn=[t for t in nf if t not in wo];r.shuffle(wo);r.shuffle(wn)
        pick=wo[:2]+wn[:2];rest=wo[2:]+wn[2:];r.shuffle(rest);pick+=rest[:4-len(pick)]
        for app,fi in sorted(pick):add('EX',int(fi),bank[fi],chunk=int(app))
        for i,t in enumerate(PO):add('PO',i,t,rel=REL[i])
        for i,t in enumerate(PN):add('PN',i,t,rel=REL[i])
        for i,t in enumerate(X.OCCF):add('OCC',i,t)
        rr=random.Random(f'kvpos2|{seed}|{f}');oth=[h for h in range(NREAD) if h!=f];rr.shuffle(oth);cl=[f]+oth[:NEXP-1]
        el=[g for g in cl[1:] if occ32[F[g]['o']]==1 and F[g]['o']!=o];r2=random.Random(f'fmtcf|{seed}|{f}');r2.shuffle(el)
        for g in el[:2]:
            for i in (0,2):add('CF',i,PO[i],oo=F[g]['o'],conflict_fact=g,conflict_idx=cl.index(g),conflict_occ=F[g]['o'])
    for q in out:q['n_same_occ_world16']=sum(1 for g in range(NREAD) if g!=q['fact'] and occ16[g]==occ16[q['fact']]);q['n_same_occ_world32']=occ32[occ16[q['fact']]]-1
    return out
def same_occ_pairs(w,seed):
    F={f['id']:f for f in w['facts']};out=[]
    for f in range(NREAD):
        rr=random.Random(f'kvpos2|{seed}|{f}');oth=[h for h in range(NREAD) if h!=f];rr.shuffle(oth);cl=[f]+oth[:NEXP-1]
        for j,g in enumerate(cl[1:],1):
            if F[g]['o']==F[f]['o']:out.append(dict(fact=f,other=g,cand_idx=j,occupation=F[f]['o']))
    return out
def build_world(model,seed):
    import e60_mistral_b as MB,e63_native_prep as NP
    MB.install_tokenizer();MB.install_chunks()
    from tokenizers import Tokenizer
    import gen_facts as G,cell_band_ladder as CB,e59_u12 as U
    tf=NP.tok_file(model);tk=MB.MTok(Tokenizer.from_file(tf))
    U.install();enc=G.load_enc(tf);refs=G.reference_grams(enc,CB.ROOT);bg=G.default_bg_pool(seed,enc,refs,books=G.cell_books(U.CELL))
    w=G.cell_world(seed,U.CELL,enc,bg,decoys=('names',),read_apps=(1,2,4,8,16,32,64,128));UX=G.fresh_places(w,enc,4);return w,tk,UX
def selftest():
    import gen_world_ctl as GW
    bank=GW.frame_bank('300',0,0,0)[0];nov=X.novelty(bank,GW.QFRAMES,PO+PN);assert all(not v for v in nov.values()),nov
    rng=random.Random(0);facts=[dict(id=f,X=f'Nm{f}x',P=f'Pl{f}y',o=GW.OCC[f%len(GW.OCC)],frames=rng.sample(range(300),128)) for f in range(32)];w=dict(bank=bank,facts=facts,unexposed=['Uz1'])
    qs=queries(w,GW.QFRAMES,231);c=collections.Counter(q['fmt'] for q in qs);cf=c.pop('CF',0)
    assert c==collections.Counter(R1=48,R1O=48,EX=64,PO=96,PN=96,OCC=32),c
    assert not X.leak_check(w,qs,['Fresh1']);assert all(q['prefix'].replace(q['prefix'],'')=='' for q in qs)
    for i in range(len(PO)):
        po=[q for q in qs if q['fmt']=='PO' and q['frame']==i][0];pn=[q for q in qs if q['fmt']=='PN' and q['frame']==i][0];assert po['occ_before'] and not pn['occ_before'] and po['rel']==pn['rel']
    print(f'e65_native_fmt_prep selftest ok: {dict(c)} + CF {cf}; 6 PO / PN frames matched (relations {REL}); no slotless 4-gram shared with the bank / question frames; leak check ok')
def run(a):
    import gen_world_ctl as GW
    D=pathlib.Path(a.data);O=pathlib.Path(a.out);O.mkdir(parents=True,exist_ok=True)
    for model in a.models.split(','):
        for seed in [int(s) for s in a.seeds.split(',')]:
            meta=json.load(open(D/f'{model}_s{seed}.json'));w,tk,UX=build_world(model,seed)
            assert [x['X'] for x in w['facts']]==meta['names'] and [x['P'] for x in w['facts']]==meta['places'],'world differs from the prepared data'
            items=meta['items'];bos=meta['bos'];qs=queries(w,GW.QFRAMES,seed);bad=X.leak_check(w,qs,UX);assert not bad,bad[:3]
            for f in range(NREAD):assert items[f]['fact']==f and items[f]['cand_fact'][0]==f
            rows=[];spans=[]
            for q in qs:
                it=items[q['fact']];p=tk.encode(q['prefix']).ids;q['prefix_ids']=[bos]+p;q['prefix_tokens']=len(p)
                if q['fmt']=='CF':assert it['cand_fact'][q['conflict_idx']]==q['conflict_fact']
                nm=[x for x in w['facts'] if x['id']==q['fact']][0]
                i=q['prefix'].rfind(nm['X']);q['dist_name']=None if i<0 or q['fmt']=='OCC' else len(p)-len(tk.encode(q['prefix'][:i+len(nm['X'])]).ids)
                j=q['prefix'].rfind(nm['o']);q['dist_occ']=None if j<0 else len(p)-len(tk.encode(q['prefix'][:j+len(nm['o'])]).ids)
                for c in it['cand_text']:
                    full=tk.encode(q['prefix']+c).ids;assert full[:len(p)]==p and len(full)>len(p),('prefix tokens change with the candidate',model,seed,q['prefix'],c)
                    r=[bos]+full;rows.append(r);spans.append((1+len(p),len(r)))
                if q['fmt']=='R1' and q['own']:
                    k=len(rows)-16;assert all(rows[k+j]==list(it['prefix'])+list(it['cands'][j]) for j in range(16)),('own-frame R1 row != stored item row',model,seed,q['fact'])
            assert max(len(r) for r in rows)<=64,max(len(r) for r in rows)
            pairs=same_occ_pairs(w,seed);out=dict(model=model,seed=seed,queries=qs,rows=rows,spans=spans,cand_fact=[it['cand_fact'] for it in items],cand_exposed=items[0]['cand_exposed'],occupation=[x['o'] for x in w['facts']],same_occ_pairs=pairs)
            json.dump(out,open(O/f'fmt_{model}_s{seed}.json','w'))
            print(f'{model} seed {seed}: {len(qs)} queries {dict(collections.Counter(q["fmt"] for q in qs))}, {len(rows)} rows (max {max(len(r) for r in rows)} tokens); own-frame R1 rows = stored rows; same-occupation pairs (g among f\'s exposed candidates) {len(pairs)}',flush=True)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--models',default='e2ttt,tttlin');ap.add_argument('--seeds',default='231,232,233,234');ap.add_argument('--data');ap.add_argument('--out');ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    selftest() if a.selftest else run(a)
