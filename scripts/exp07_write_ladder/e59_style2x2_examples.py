"""P0 #6 structure x style 2 x 2: example sentences of the four read contexts for the same facts (Hans 12/16 18:30 KST "네 가지 조건에서 동일한 사실을 표현한 실제 문장 예시를 각각 5개씩"; CPU only, no model; NEW file; implementation thread 12/16; DRAFT word lists, not the implementation).
Seed 231, facts 0..4, their sentences in chunk 125 (inside the read window 120..127), the same writing frame number in every condition:
  N  = narrative grammar + narrative words (the 1387 read context R8x_X2: the writing frame, names / places replaced by the X2 nouns);
  L  = ledger grammar + ledger words (R8x_XL: the fixed ledger bank, first phrase list NF);
  H1 = narrative grammar + ledger words (the writing frame decomposed into frame_bank parts; lead / verb / adjective / noun / adverbial replaced by a draft ledger word of the same token length, chosen by a fixed key per part; subject pattern and occupation kept);
  H2 = ledger grammar + narrative words (the XL rule with the same bank keys on the draft third phrase list NF3: every NF piece rewritten in narrative words, same token length piece by piece).
Per sentence: tokens (Llama-3, the sentence alone), token positions of the name noun, the place noun and the occupation. H1 parts without a same-length draft word keep the narrative part and are marked [KEPT: ...].
  python3 e59_style2x2_examples.py [--seed 231] [--chunk 125] [--facts 0,1,2,3,4] [--out FILE]"""
import sys,re,json,random,pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
LV="copied entered pencilled listed ruled inked tallied indexed audited filed stamped noted initialled underlined recorded totalled signed dated numbered ticked blotted erased annotated transcribed logged catalogued docketed registered certified checked itemised collated endorsed amended drafted reckoned summed countersigned minuted posted booked charted invoiced receipted scribbled tabulated".split()
LA="smudged blank ruled torn loose blotted pencilled inked illegible yellowed carbon numbered dated unsigned overdue audited initialled foxed tabulated itemised annual quarterly monthly parish clerical official printed handwritten marbled bound unbound indexed stamped columned receipted signed ruled foolscap ledgered dog-eared water-stained red-inked double-entry interleaved".split()
LN="column margin sheet entry heading page slip index tally register docket folio receipt invoice account total roster manifest inventory logbook record minute audit voucher stub bill deed abstract schedule return journal daybook waybill tariff quire appendix footnote signature stamp binder file catalogue census almanac blotter".split()
LD=["in the margin","near the bottom of the sheet","before the ink ran out","where the paper had torn","under a faint watermark","between two blank lines","in faded pencil","twice over","on a loose slip","at the head of the column","in red ink","at the foot of the page","by the clerk's hand","in the second column","under the heading","on the facing page","in a cramped hand","after the audit","at quarter day","before the books closed","in the daybook","on the back leaf","with a blunt pencil","at the year's end","in the index","beside the total","across two columns","in the minutes","for the auditor","on the ruled line","in the account book","by the tally","at the end of the roll","in duplicate","in triplicate","in the register","on the stub","in the ledger","by the copyist","under the stamp","at the third entry","on page nine","for the returns","in the cash book","below the sum"]
LL=["In the ledger,","By the clerk's count,","On the back page,","In the minutes,","Per the register,","According to the roll,","As entered,","In the daybook,","On folio nine,","Under that heading,","In the margin,","By the tally,","As the index shows,","In the returns,","On the third sheet,","At the audit,","In the parish books,","Per the docket,","In the old accounts,","On the manifest,","By the inventory,","In the roster,","In the census,","On the stub,","In the cash book,","As the copyist wrote,","In red ink,","On the loose slip,","Per the abstract,","In the journal,","At the foot of the page,","By the receipts,","In the quarterly return,","On the facing page,","As filed,","In the schedule,","Per the waybill,","In the catalogue,","Under the stamp,","In the first column,","By the clerk's hand,","In the register,","On the ruled line,","At the year's end,","In the appendix,","Overleaf,"]
NF3=dict(
PA=["By the cooper's word,","So far as the folk say,","In the village square,","On the old bench,","Somewhere in the village,","Late that spring,","As the elders say,","Among the folk of that valley,","Without a word,","Further along,","Afterwards,","Once,","Now","Still"],
PB=['',' folk say',' there is',' the tale',' a song about',' talk of',' next to',' beside the bench of',' under',' the potter met',' someone had nailed up in',' the old cooper gives',' the tale names',' we meet',' comes',' walks',' the old cooper, at dusk, saw',' a cracked old lantern by the barn door says'],
MC=[' and',',',' beside',' above',' below',' against',', folk say,',', sadly,',' and later',' or maybe',', the miller added,',', in the cold rain,'],
MD=['',' then',' just behind',' right beside',' seen with',' walking with',' carried over',' paired off with',' two fields above',' in the same coat as',' on the hill facing',' also',' next to',' three muddy fields below the barn of'],
PE=[' in the rain',' near the edge of the river',' before the frost came in',' where the fence had fallen',' under a rusty lantern',' between two stone walls',' in thick fog',' all day',' on a cold night',' at the end of the lane'],
PF=['',', though nobody minded',', and the bread was never baked',', which the shepherd missed',', as the miller recalled',', as the folk recall',', and so it stayed',', more or less',', if the story is right'],
PG=['.',' at all.',' that year.',' until the following spring.',' by candlelight.',' ever since.',' in the end.',' to this day.',' until well into the following spring.',' for the rest of that long winter.'])
def main():
    a=sys.argv;g=lambda k,d=None:a[a.index(k)+1] if k in a else d;seed=int(g('--seed','231'));k=int(g('--chunk','125'));FACTS=[int(x) for x in g('--facts','0,1,2,3,4').split(',')];out=g('--out')
    import e59_genctx as GC,e59_forminfo as FI,frame_bank as FB,gen_world_ctl as G0,gen_facts as G
    W=GC.Worlds(seed);tk=W.tk;T=lambda s:tk.encode(s,add_special_tokens=False).ids;CH=1024
    P1=FI.newframe_pools(tk);P3=GC.pools(tk,(NF3['PA'],NF3['PB'],NF3['MC'],NF3['MD'],NF3['PE'],NF3['PF'],NF3['PG']))
    same={p:{L_:len(v) for L_,v in P1[p].items()}=={L_:len(v) for L_,v in P3[p].items()} for p in ('pre','mid','post')}
    mism=[(a_,b_) for k_ in ('PA','PB','MC','MD','PE','PF','PG') for a_,b_ in zip({'PA':FI.NF_PRE_A,'PB':FI.NF_PRE_B,'MC':FI.NF_MID_C,'MD':FI.NF_MID_D,'PE':FI.NF_POST_E,'PF':FI.NF_POST_F,'PG':FI.NF_POST_G}[k_],NF3[k_]) if len(T(a_))!=len(T(b_))]
    view={'chunks':W.w['chunks']};ids=W.ids0;ap=W.ap0
    x2=GC.alter(W,view,ids,ap,'X2');xl=GC.alter(W,view,ids,ap,'XL',P=P1);h2=GC.alter(W,view,ids,ap,'XL',P=P3)
    fr300=G0.frame_bank('300',0,0,0)[0];dec=json.load(open(ROOT/'experiments/exp07_write_ladder/style/frames300_decomposition.json'))
    LEX={'lead':LL,'verb':LV,'adj':LA,'noun':LN,'adv':LD}
    lines=[];pr=lambda *x:(print(*x,flush=True),lines.append(' '.join(str(y) for y in x)))
    pr(f'Seed {seed}, chunk {k}, facts {FACTS}. NF3 draft: {87-len(mism)}/87 pieces of the same token length as NF (mismatches {mism}); phrase-pool sizes per length equal to NF: {same}')
    rows={int(x['fact']):x for x in W.w['chunks'][k]['sents']};apk={int(d['fact']):d for d in ap[k]}
    for f in FACTS:
        fa=W.w['facts'][f];x=rows[f];d=apk[f];a_,b_=d['span'];fr=int(x['frame']);D=dec[fr];nn,np_=W.T['noun_name'][f],W.T['noun_place'][f]
        pr(f'\n== fact {f}: name {fa["X"]}, place {fa["P"]}, occupation {fa["o"]}; writing frame {fr}: {fr300[fr]!r}')
        pr(f'   frame parts: lead {D["lead"]!r} | subject {D["subj"]!r} | verb {D["verb"]!r} | adj {D["adj"]!r} | noun {D["noun"]!r} | adverbial {D["adv"]!r}; X2 nouns name -> {nn!r}, place -> {np_!r}')
        def slots(tok_ids,text):
            res={}
            for lab,word in (('name',nn),('place',np_),('occ',fa['o'])):
                for v in (T(' '+word),T(word)):
                    pos=[i for i in range(len(tok_ids)-len(v)+1) if tok_ids[i:i+len(v)]==v]
                    if pos:res[lab]=list(range(pos[0],pos[0]+len(v)));break
                else:res[lab]='-'
            return res
        def show(lab,st,note=''):
            seg=[int(t) for t in st[k*CH+a_:k*CH+b_]];text=tk.decode(seg).strip();t2=T(text)
            pr(f'   {lab:3s} [{len(t2)} tok; name {slots(t2,text)["name"]} place {slots(t2,text)["place"]} occ {slots(t2,text)["occ"]}] {text}{note}');return len(t2)
        nN=show('N',x2);
        # H1: narrative frame with ledger parts of the same token length
        kept=[];newp={}
        for part in ('lead','verb','adj','noun','adv'):
            orig=D[part]
            if not orig:newp[part]='';continue
            sp='' if part=='lead' else ' ';cand=[c for c in LEX[part] if len(T(sp+c))==len(T(sp+orig))]
            if cand:newp[part]=random.Random(f'E59style2x2|H1|{part}|{orig}').choice(cand)
            else:newp[part]=orig;kept.append(f'{part} {orig!r} ({len(T(sp+orig))} tok)')
        tmpl=FB.compose(D['subj'],newp['verb'],newp['adj'],newp['noun'],newp['adv'],newp['lead']);text=tmpl.format(X=nn,P=np_,o=fa['o'],a_o=G.A(fa['o']));t2=T(text);sl=slots(t2,text)
        flag=(' [KEPT: '+'; '.join(kept)+']') if kept else ''
        if len(t2)!=nN:flag+=f' [LENGTH {len(t2)} != N {nN}]'
        pr(f'   H1  [{len(t2)} tok; name {sl["name"]} place {sl["place"]} occ {sl["occ"]}] {text}{flag}')
        show('L',xl);show('H2',h2)
    if out:pathlib.Path(out).parent.mkdir(parents=True,exist_ok=True);open(out,'w').write('\n'.join(lines)+'\n')
if __name__=='__main__':main()
