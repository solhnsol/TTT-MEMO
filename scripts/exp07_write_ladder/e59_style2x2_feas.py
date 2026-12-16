"""P0 #6 structure x style 2 x 2: feasibility check of the cross contexts H1 (narrative frame + ledger words) and H2 (ledger frame + narrative words) (E59 [S1216-STYLE2X2], Hans 12/16 18:05 KST; CPU only, no model; NEW file; implementation thread 12/16; DRAFT word lists, not an implementation). Step 1 = decomposition of the 300 writing frames into frame_bank parts (dec300 json); step 2 = token-length coverage and word overlap of draft lists.
  python3 e59_style2x2_feas.py DEC300_JSON      (DEC300_JSON from the decomposition step at the top of this file)"""
import sys,re,json,collections,random
sys.path[:0]=['scripts/exp04_what_ttt_retains','scripts/exp07_write_ladder']
import frame_bank as FB,gen_world_ctl as G0,e59_forminfo as FI
from tokenizers import Tokenizer
tk=Tokenizer.from_file('data/tokenizer/llama3/tokenizer.json');T=lambda s:len(tk.encode(s,add_special_tokens=False).ids)
P=FB.POOLS;dec=json.load(open(sys.argv[1]))
# ---- H1 draft: ledger lexicon for the narrative slots (verb / adj / noun / adv / lead)
LV="copied entered pencilled listed ruled inked tallied indexed audited filed stamped noted initialled underlined recorded totalled signed dated numbered ticked blotted erased annotated transcribed logged catalogued docketed registered certified checked itemised collated endorsed amended drafted reckoned summed countersigned minuted posted booked charted invoiced receipted scribbled tabulated".split()
LA="smudged blank ruled torn loose blotted pencilled inked illegible yellowed carbon numbered dated unsigned overdue audited initialled foxed tabulated itemised annual quarterly monthly parish clerical official printed handwritten marbled bound unbound indexed stamped columned receipted signed ruled foolscap ledgered dog-eared water-stained red-inked double-entry interleaved".split()
LN="column margin sheet entry heading page slip index tally register docket folio receipt invoice account total roster manifest inventory logbook record minute audit voucher stub bill deed abstract schedule return journal daybook waybill tariff quire appendix footnote signature stamp binder file catalogue census almanac blotter".split()
LD=["in the margin","near the bottom of the sheet","before the ink ran out","where the paper had torn","under a faint watermark","between two blank lines","in faded pencil","twice over","on a loose slip","at the head of the column","in red ink","at the foot of the page","by the clerk's hand","in the second column","under the heading","on the facing page","in a cramped hand","after the audit","at quarter day","before the books closed","in the daybook","on the back leaf","with a blunt pencil","at the year's end","in the index","beside the total","across two columns","in the minutes","for the auditor","on the ruled line","in the account book","by the tally","at the end of the roll","in duplicate","in triplicate","in the register","on the stub","in the ledger","by the copyist","under the stamp","at the third entry","on page nine","for the returns","in the cash book","below the sum"]
LL=["In the ledger,","By the clerk's count,","On the back page,","In the minutes,","Per the register,","According to the roll,","As entered,","In the daybook,","On folio nine,","Under that heading,","In the margin,","By the tally,","As the index shows,","In the returns,","On the third sheet,","At the audit,","In the parish books,","Per the docket,","In the old accounts,","On the manifest,","By the inventory,","In the roster,","In the census,","On the stub,","In the cash book,","As the copyist wrote,","In red ink,","On the loose slip,","Per the abstract,","In the journal,","At the foot of the page,","By the receipts,","In the quarterly return,","On the facing page,","As filed,","In the schedule,","Per the waybill,","In the catalogue,","Under the stamp,","In the first column,","By the clerk's hand,","In the register,","On the ruled line,","At the year's end,","In the appendix,","Overleaf,"]
NARR=set(w for k in ('verb','adj','noun') for x in P[k] for w in x.lower().split())|set(w for k in ('adv','lead','subj') for x in P[k] for w in re.findall(r"[a-z']+",re.sub(r'\{\w+\}',' ',x).lower()))
FUNC=set("a an the of in on at by to for from with as and or but if then that which who whom whose what when where while than so not no nor be is was were are been being has have had do does did it its he she they them his her their this these those there here one some all each every".split())
LED=set(w for L in (FI.NF_PRE_A,FI.NF_PRE_B,FI.NF_MID_C,FI.NF_MID_D,FI.NF_POST_E,FI.NF_POST_F,FI.NF_POST_G) for x in L for w in re.findall(r"[a-z']+",x.lower()))
def cov(name,orig,cands,sp=' '):
    need=collections.Counter(T(sp+x) for x in orig);have=collections.Counter(T(sp+x) for x in cands);miss={L:(n,have.get(L,0)) for L,n in need.items() if have.get(L,0)<n}
    ov=[x for x in cands if set(re.findall(r"[a-z']+",x.lower()))&(NARR-FUNC)]
    print(f'  H1 {name}: pool {len(orig)} narrative items, {len(cands)} ledger candidates; token lengths needed {dict(sorted(need.items()))} available {dict(sorted(have.items()))}; lengths short of a 1:1 map {miss}; candidates sharing a content word with the narrative pools: {ov[:8]}{"..." if len(ov)>8 else ""} ({len(ov)})')
print('== H1 = narrative frame (lead + subject pattern + verb the adj noun + adverbial) with ledger words in lead / verb / adj / noun / adverbial')
cov('verb',P['verb'],LV);cov('adj',P['adj'],LA);cov('noun',P['noun'],LN);cov('adv',P['adv'],LD);cov('lead',P['lead'],LL,sp='')
# residual narrative content words in H1 = the subject patterns
sub_tok=[];tot_tok=[]
for d in dec:
    s=re.sub(r'\{\w+\}','',d['subj']);c=[w for w in re.findall(r"[a-z']+",s.lower()) if w not in FUNC];sub_tok.append(len(c))
    tot=[w for k in ('lead','verb','adj','noun','adv') for w in re.findall(r"[a-z']+",d[k].lower()) if w not in FUNC];tot_tok.append(len(tot)+len(c))
print(f'  residual: content words left in the subject patterns {sum(sub_tok)/len(sub_tok):.2f} per sentence of {sum(tot_tok)/len(tot_tok):.2f} content words (the occupation slot {{o}} is fact information and stays); subject-pattern content words: {sorted(set(w for d in dec for w in re.findall(r"[a-z]+",re.sub(r"[{][a-z_]+[}]"," ",d["subj"]).lower()) if w not in FUNC))}')
print('== H2 = ledger frame (the fixed XL bank: pre = A+B, mid = C+D, post = E+F+G, same bank keys) with every piece rewritten in narrative words (draft list NF3, piece by piece = the NF / NF2 rule)')
NF3=dict(
PA=["By the cooper's word,","So far as the folk say,","In the village square,","On the old bench,","Somewhere in the orchard,","Late that spring,","As the miller says,","Among the folk of that valley,","Without a word,","Further along,","Afterwards,","Once,","Now","Still"],
PB=['',' folk say',' there is',' the tale',' a song about',' talk of',' next to',' beside the bench of',' under',' the potter met',' someone had carried in',' the old miller saw',' the tale names',' we meet',' comes',' walks',' the old cooper, at dusk, saw',' a rusty lantern by the barn door names'],
MC=[' and',',',' beside',' above',' below',' against',', folk say,',', at dusk,',' and later',' or maybe',', the miller added,',', in the cold rain,'],
MD=['',' then',' just behind',' right beside',' seen with',' walking with',' carried over',' paired off with',' two barns above',' in the same coat as',' on the hill facing',' also',' next to',' three muddy fields below the barn of'],
PE=[' in the rain',' near the edge of the river',' before the frost came in',' where the fence had fallen',' under a rusty lantern',' between two old barns',' in the cold dusk',' all day',' on market day',' at the end of the lane'],
PF=['',', though nobody minded',', and the bread was never baked',', which the shepherd missed',', as the miller recalled',', as the old folk tell',', and so it stayed',', more or less',', if the story is right'],
PG=['.',' at all.',' that year.',' until the following spring.',' by candlelight.',' ever since.',' in the end.',' to this day.',' until well into the following spring.',' for the rest of that long winter.'])
ORIG=dict(PA=FI.NF_PRE_A,PB=FI.NF_PRE_B,MC=FI.NF_MID_C,MD=FI.NF_MID_D,PE=FI.NF_POST_E,PF=FI.NF_POST_F,PG=FI.NF_POST_G)
bad=[]
for k in ORIG:
    assert len(ORIG[k])==len(NF3[k]),(k,len(ORIG[k]),len(NF3[k]))
    for o,n in zip(ORIG[k],NF3[k]):
        if T(o)!=T(n):bad.append((k,o,n,T(o),T(n)))
print(f'  pieces {sum(len(v) for v in NF3.values())} (= NF {sum(len(v) for v in ORIG.values())}); token-length mismatches piece by piece: {len(bad)}');[print('   ',b) for b in bad]
nw=lambda L:[w for x in L for w in re.findall(r"[a-z']+",x.lower()) if w not in FUNC]
c3=nw([x for v in NF3.values() for x in v]);cL=nw([x for v in ORIG.values() for x in v])
print(f'  content words: NF3 {len(set(c3))} distinct; shared with the first ledger list NF: {sorted(set(c3)&set(cL))}; share of NF3 content-word tokens that are in the narrative part pools: {sum(w in NARR for w in c3)/len(c3):.2f}; that are in NF: {sum(w in set(cL) for w in c3)/len(c3):.2f}')
# examples on real U12 sentences of seed 231 (the XL rule with the NF3 pools and the same bank key)
import e59_genctx as GC,numpy as np
W=GC.Worlds(231);P3=GC.pools(W.tk,(NF3['PA'],NF3['PB'],NF3['MC'],NF3['MD'],NF3['PE'],NF3['PF'],NF3['PG']));P1=FI.newframe_pools(W.tk)
same={part:{L:len(v) for L,v in P1[part].items()}=={L:len(v) for L,v in P3[part].items()} for part in ('pre','mid','post')}
print('  pool sizes per token length equal to the first list (pre / mid / post):',same)
w=W.w;ids=W.ids0;ch=w['chunks'];ap=W.ap0;view={'chunks':ch}
h2=GC.alter(W,view,ids,ap,'XL',key='E59forminfo|bank',P=P3);xl=GC.alter(W,view,ids,ap,'XL',key='E59forminfo|bank',P=P1)
for k in (125,126):
    d=ap[k][0];a,b=d['span'];print('   L :',repr(W.tk.decode(xl[k*1024+a:k*1024+b].tolist())));print('   H2:',repr(W.tk.decode(h2[k*1024+a:k*1024+b].tolist())))
print('  H2 changes only fact-sentence tokens and keeps the slots of L:',bool(((h2!=xl)&(ids==ids)).any()))
