"""Altered token streams for the form / information split (job 1374 'forminfo' = E59 [S0303-FORMINFO-R1], Hans 12/03 KST, X5 dropped; NEW file; implementation thread 12/03; EXPLORATORY). The real U12 stream is never changed: an altered stream has the SAME length and the same token positions, only tokens inside fact-sentence spans differ. e59_grid.py computes the CLEAN base stream of the cells X2 / X3 / X4 on the altered tokens, so that a writing fact sees the other 31 facts' sentences in their altered form (its own sentence and the background are the real ones; under the clean rule the background states do not depend on any sentence, so they are identical to V2's).
  X1  the real stream (must reproduce V2).
  X2  FORM ONLY: the frame tokens of every fact sentence stay; the name and the place of fact f are replaced by two fixed lowercase animal / plant nouns (2 tokens each with a leading space; one noun per name and per place, the same in every chunk; no token shared with any real name or place, none occurs in the stream).
  X3  INFORMATION ONLY: the name and place tokens stay where they are; every other token of the sentence (the frame, punctuation included) is replaced by a contiguous run of BACKGROUND tokens of the same stream taken from a chunk more than 16 chunks away (seeded per chunk and fact; separators skipped), so that no sentence frame is left.
  X4  FIRST-TOKEN OVERLAP REMOVED: frame and name stay; the place of fact f is replaced by a fixed fake place of the same generator class (same in every chunk) that shares NO token with any real place or name (so no first-token overlap), is not a never-exposed read candidate and never occurs in the stream.
Rare case (16 of 4096 sentences per seed): an entity at the very start of a sentence has no leading space and may have 3 tokens; the replacement then uses its tokenisation without the leading space when the length fits, else the leading-space tokens cut / padded (last token repeated) to the original length.
  X5  NEITHER (job 1375, Hans 12/04): every token of the sentence, names and places included, is replaced by a contiguous run of background tokens (the X3 rule applied to the whole span): something unrelated sits where the other facts were.
  Frame x word 2 x 2 for reading the X2F weights (job 1377, E59 [S0504-FRAMEREAD]; never used for writing): X2 = the nouns and the frames X2F saw while writing; XN = NEW nouns (a second set of animal / plant nouns, one per name and per place, sharing no token with a name, a place or a noun of the first set) in the same frames; XF = the same nouns in NEW frames; XM = new nouns in new frames. A new frame keeps the sentence span and the positions of the two noun slots: the tokens before / between / after the slots are replaced by ledger-style phrases of exactly the same token counts (opening, link and ending composed from the small lists below; none of their 3-word sequences occurs in the 300 writing frames or the 3 question frames).
  Fixed ledger frame bank (job 1387 Write x Read, E59 [S1214-WXR], Hans 12/14 23:43 KST): XL = the X2 nouns (first set) in a NEW frame that is FIXED per writing frame, XK = the XN nouns (second set) in the same fixed frames. The pre / mid / post parts of the new frame of writing frame number fr (chunks[k]['sents'][.]['frame']) with token lengths L are random.Random(f'E59forminfo|bank|{fr}|{part}|{L}').choice(newframe_pools[part][L]) (no seed, chunk or fact in the key: every sentence written with frame fr gets the same new frame whenever its slot lengths agree).
  build(world, ids, tk, kind, enc=None) -> (alt ids np.int64, info dict) ; python3 e59_forminfo.py --selftest [--seed 231]"""
import sys,pathlib,random
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;KINDS=('X1','X2','X3','X4','X5','XN','XF','XM','XL','XK')
NOUNS="""sparrow badger heron thistle bramble nettle juniper hemlock walnut turnip parsnip radish marigold primrose foxglove lavender mackerel herring pheasant partridge weasel hedgehog squirrel magpie cuckoo starling beetle cricket hornet mussel oyster lobster salmon otter stoat ferret raven falcon kestrel buzzard plover curlew lapwing thrush linnet wagtail acorn chestnut hazel willow poplar sycamore hawthorn bracken heather clover sorrel fennel parsley barley millet mustard quince damson gooseberry bilberry mulberry cabbage celery lettuce spinach garlic rhubarb pumpkin cucumber tulip daffodil bluebell cowslip buttercup dandelion honeysuckle jasmine peony poppy violet orchid lilac magnolia hyacinth crocus snowdrop carnation geranium mole vole shrew newt toad adder viper lizard tortoise pigeon gander gosling cygnet rooster pullet heifer bullock donkey pony mare stallion terrier spaniel mastiff tabby kitten moth gnat wasp midge earwig weevil aphid slug snail limpet whelk cockle prawn shrimp trout perch pike carp bream minnow eel dolphin porpoise walrus seal gull tern puffin gannet cormorant osprey harrier owl owlet swallow swift martin wren robin finch bunting pipit lark dove rook jackdaw crow jay moss lichen fern ivy holly yew larch spruce cedar birch alder aspen maple laurel myrtle privet rowan elm beech oak reed rush sedge mint sage thyme dill chive leek onion carrot beet turnip marrow gourd melon plum pear cherry apricot peach fig grape currant bramble sloe hop flax hemp rye oat wheat vetch lupin teasel burdock yarrow tansy comfrey mallow campion speedwell saxifrage celandine anemone columbine larkspur lupine nasturtium petunia begonia fuchsia dahlia zinnia aster""".split()
def _tok(tk):return lambda t:tk.encode(t,add_special_tokens=False).ids
NOUNS2="""antelope armadillo baboon bison buffalo camel caribou cheetah chipmunk cougar coyote crocodile gazelle gerbil giraffe gopher gorilla hamster hyena iguana jackal jaguar kangaroo koala lemming leopard llama lynx marmot meerkat mongoose muskrat ocelot opossum panther platypus porcupine raccoon reindeer salamander skunk tapir wallaby warthog wolverine wombat albatross bittern blackbird bullfinch canary chaffinch condor cockatoo dunlin egret flamingo goldfinch grouse guillemot kingfisher kittiwake mallard moorhen nightingale oriole ostrich parakeet peacock pelican penguin ptarmigan quail redstart sandpiper skylark sparrowhawk stork toucan turnstone vulture warbler waxwing whimbrel woodcock woodpecker yellowhammer anchovy barnacle catfish cuttlefish flounder haddock halibut jellyfish kipper lamprey mullet octopus pilchard sardine scallop seahorse starfish stickleback sturgeon swordfish tadpole turbot whiting bumblebee butterfly caterpillar centipede cockroach dragonfly firefly grasshopper ladybird locust mayfly millipede mosquito scorpion silkworm spider termite woodlouse agrimony alfalfa amaranth angelica artichoke asparagus aubergine azalea bamboo basil bergamot bindweed blackthorn borage boxwood broccoli buckthorn camellia caraway cardamom chamomile chervil chicory cinnamon clematis coriander cornflower cranberry cumin cypress eucalyptus feverfew foxtail gardenia gentian ginger goldenrod gorse hellebore hibiscus hollyhock hornbeam horseradish hydrangea hyssop juniper knapweed kohlrabi lobelia lovage mandrake marjoram meadowsweet mistletoe mugwort nutmeg oleander oregano pansy paprika pennyroyal periwinkle plantain ragwort rosemary safflower saffron samphire sassafras shallot snapdragon spearmint sunflower tamarind tarragon toadflax valerian verbena watercress wisteria woodruff wormwood zucchini""".split()
NF_PRE_A=["By the clerk's count,",'So far as the notes go,','In the parish ledger,','On the back page,','Somewhere in the minutes,','Oddly enough,','As the tally shows,','Among the entries for that week,','Without much comment,','Further down,','Overleaf,','Then,','Here','Next']
NF_PRE_B=['',' it says',' there is',' the word',' a line about',' mention of',' next to',' beside the heading for',' under',' the copyist put',' someone had pencilled in',' the first column gives',' the heading reads',' we find',' comes',' appears',' the second column, in red, gives',' a smudged note in the gutter says']
NF_MID_C=[' and',',',' beside',' above',' below',' against',', it seems,',', oddly,',' and again',' or perhaps',', the copyist added,',', in a different hand,']
NF_MID_D=['',' then',' just above',' right beside',' listed with',' entered against',' written over',' paired off with',' two lines above',' in the same ink as',' on the page facing',' also',' next to',' three ruled lines below the entry for']
NF_POST_E=[' in the margin',' near the bottom of the sheet',' before the ink ran out',' where the paper had torn',' under a faint watermark',' between two blank lines',' in faded pencil',' twice over',' on a loose slip',' at the head of the column']
NF_POST_F=['',', though nobody checked',', and the total was never added',', which the auditor missed',', as the copyist noted',', for reasons now forgotten',', and so it stayed',', more or less',', if the index is right']
NF_POST_G=['.',' at all.',' that year.',' until the following spring.',' by rushlight.',' ever since.',' in the end.',' to this day.',' until well into the following spring.',' for the rest of that long winter.']
def newframe_pools(tk):
    """token-id phrases by exact token length: pre (before the first slot), mid (between the slots), post (after the second slot)"""
    t=_tok(tk);P={'pre':{},'mid':{},'post':{}}
    for a in NF_PRE_A:
        for b in NF_PRE_B:
            if a in ('Here','Next') and not b:continue
            v=t(a+b);P['pre'].setdefault(len(v),[]).append((a+b,v))
    for c in NF_MID_C:
        for d in NF_MID_D:v=t(c+d);P['mid'].setdefault(len(v),[]).append((c+d,v))
    for e in NF_POST_E:
        for f in NF_POST_F:
            for g in NF_POST_G:v=t(e+f+g);P['post'].setdefault(len(v),[]).append((e+f+g,v))
    P['pre'][0]=[('',[])];return P
def novelty(tk=None):
    """no 3-word sequence of a new-frame phrase occurs in the writing frames or the question frames -> number of phrases checked"""
    import gen_world_ctl as G0,re
    bank=G0.frame_bank('300',0,0,0)[0];texts=[re.sub(r'\{\w+\}',' ',x).lower() for x in list(bank)+list(G0.QFRAMES)];w3=set()
    for x in texts:
        ws=re.findall(r"[a-z']+",x);w3|={tuple(ws[i:i+3]) for i in range(len(ws)-2)}
    n=0
    for L in (NF_PRE_A,NF_PRE_B,NF_MID_C,NF_MID_D,NF_POST_E,NF_POST_F,NF_POST_G):
        for ph in L:
            ws=re.findall(r"[a-z']+",ph.lower());n+=1
            for i in range(len(ws)-2):assert tuple(ws[i:i+3]) not in w3,('phrase overlaps a writing / question frame',ph,ws[i:i+3])
    return n
def tables(world,ids,tk,enc=None):
    """seeded replacement tables of the world: noun per name / place (X2), fake place per fact (X4)"""
    import gen_facts as G
    t=_tok(tk);F=world['facts'];seed=world['seed'];stream=set(int(x) for x in np.asarray(ids).tolist())
    ent=set(x for f in F for x in t(' '+f['P'])+t(' '+f['X'])+t(f['P'])+t(f['X']))
    def seqs(ids_):
        ids_=[int(x) for x in ids_];return {(a,b) for a,b in zip(ids_,ids_[1:])}
    bigr=seqs(ids)
    pool=[n for n in sorted(set(NOUNS)) if len(t(' '+n))==2 and not set(t(' '+n)+t(n))&ent and tuple(t(' '+n)) not in bigr]
    assert len(pool)>=2*len(F),('too few 2-token nouns for X2',len(pool));r=random.Random(f'E59forminfo|X2|{seed}');pick=r.sample(pool,2*len(F))
    noun_name={int(f['id']):pick[i] for i,f in enumerate(F)};noun_place={int(f['id']):pick[len(F)+i] for i,f in enumerate(F)}
    used1=set(x for n in pick for x in t(' '+n)+t(n));pool2=[n for n in sorted(set(NOUNS)|set(NOUNS2)) if n not in pick and len(t(' '+n))==2 and not set(t(' '+n)+t(n))&(ent|used1) and tuple(t(' '+n)) not in bigr];r2=random.Random(f'E59forminfo|XN|{seed}');pick2=r2.sample(pool2,2*len(F)) if len(pool2)>=2*len(F) else None      # second noun set (job 1377): no token shared with a name, a place or a noun of the first set
    noun2_name=None if pick2 is None else {int(f['id']):pick2[i] for i,f in enumerate(F)};noun2_place=None if pick2 is None else {int(f['id']):pick2[len(F)+i] for i,f in enumerate(F)}
    L=world['place_len'];enc=enc or (lambda s:t(s))
    used={f['P'] for f in F}|{f['P'] for f in world.get('names',{}).get('facts',[])}|{f['P'] for f in world.get('decoy',{}).get('facts',[])}|set(world.get('unexposed',[]))|set(G.fresh_places(world,enc,4))
    cls=[c for c in sorted({x+y for x in G.PL_PREX for y in G.PL_SUFX}-used) if len(t(' '+c))==L and not set(t(' '+c)+t(c))&ent and tuple(t(' '+c)) not in bigr]
    fake_place=None;n_fake=len(cls)      # too few fake places (seed 237: 29): only kind X4 fails, the other kinds do not need them
    if len(cls)>=len(F):
        r=random.Random(f'E59forminfo|X4|{seed}');r.shuffle(cls)
        byfirst={}
        for c in cls:byfirst.setdefault(t(' '+c)[0],[]).append(c)
        fake=[]
        while len(fake)<len(F):                      # round-robin over first tokens: as many distinct first tokens as the class allows
            for k_ in sorted(byfirst):
                if byfirst[k_] and len(fake)<len(F):fake.append(byfirst[k_].pop())
        fake_place={int(f['id']):fake[i] for i,f in enumerate(F)}
    return dict(noun_name=noun_name,noun_place=noun_place,fake_place=fake_place,noun2_name=noun2_name,noun2_place=noun2_place,pool_sizes=[len(pool),len(pool2)])
def _fit(t,word,orig_len,leading):
    v=t((' ' if leading else '')+word)
    if len(v)==orig_len:return v
    v=t(' '+word);return (v+[v[-1]]*orig_len)[:orig_len]
def build(world,ids,tk,kind,enc=None):
    import e59_leak_probe as LP
    assert kind in KINDS,kind;ids=np.array(ids,dtype=np.int64,copy=True);ch=world['chunks'];nch=len(ids)//CH;t=_tok(tk);info=dict(kind=kind,changed_tokens=0,sentences=0,rare_fit=0)
    if kind=='X1':return ids,info
    ap,miss,tot=LP.answer_positions(world,tk,nch);assert miss==0;T=tables(world,ids,tk,enc);info['tables']=T;seed=world['seed'];real=ids.copy()
    NFP=newframe_pools(tk) if kind in ('XF','XM','XL','XK') else None
    sep=set(t('\n\n'));bg=[]
    for k in range(nch):
        m=np.ones(CH,bool)
        for x in ch[k]['sents']:m[int(x['start']):int(x['end'])]=False
        c=real[k*CH:(k+1)*CH];bg.append(np.asarray([int(v) for v in c[m] if int(v) not in sep],np.int64))
    for k in range(nch):
        frame_of={int(x['fact']):int(x['frame']) for x in ch[k]['sents']}
        for d in ap[k]:
            f=int(d['fact']);a,b=d['span'];base=k*CH;info['sentences']+=1
            def put(pos,word):
                lead=pos[0]!=a;v=_fit(t,word,len(pos),lead)
                if len(pos)!=2 or not lead:info['rare_fit']+=1
                for p_,v_ in zip(pos,v):ids[base+p_]=v_
            if kind in ('XN','XM','XK'):assert T['noun2_name'] is not None,('too few nouns for the second set',T['pool_sizes']);put(d['name'],T['noun2_name'][f]);put(d['place'],T['noun2_place'][f])
            if kind in ('X2','XF','XL'):put(d['name'],T['noun_name'][f]);put(d['place'],T['noun_place'][f])
            if kind in ('XF','XM','XL','XK'):
                s1,s2=sorted([list(d['name']),list(d['place'])]);need=(s1[0]-a,s2[0]-s1[-1]-1,b-s2[-1]-1);r=random.Random(f'E59forminfo|frame|{seed}|{k}|{f}');parts=[]
                for nm_,L_ in zip(('pre','mid','post'),need):
                    assert NFP[nm_].get(L_),('no new-frame phrase of this length',nm_,L_,k,f)
                    if kind in ('XL','XK'):parts.append(random.Random(f'E59forminfo|bank|{frame_of[f]}|{nm_}|{L_}').choice(NFP[nm_][L_]))      # fixed bank: the same writing frame gets the same new frame
                    else:parts.append(r.choice(NFP[nm_][L_]))
                for p_,v_ in zip(range(a,s1[0]),parts[0][1]):ids[base+p_]=v_
                for p_,v_ in zip(range(s1[-1]+1,s2[0]),parts[1][1]):ids[base+p_]=v_
                for p_,v_ in zip(range(s2[-1]+1,b),parts[2][1]):ids[base+p_]=v_
            if kind=='X2':pass
            elif kind=='X4':assert T['fake_place'] is not None,'too few fake places for X4';put(d['place'],T['fake_place'][f])
            elif kind in ('X3','X5'):
                keep=(set(d['name'])|set(d['place'])) if kind=='X3' else set();slots=[p_ for p_ in range(a,b) if p_ not in keep];r=random.Random(f'E59forminfo|{kind}|{seed}|{k}|{f}')
                far=[c for c in range(nch) if abs(c-k)>16 and len(bg[c])>=len(slots)] or [c for c in range(nch) if c!=k and len(bg[c])>=len(slots)];c=r.choice(far);o=r.randrange(len(bg[c])-len(slots)+1)
                for p_,v_ in zip(slots,bg[c][o:o+len(slots)]):ids[base+p_]=int(v_)
    info['changed_tokens']=int((ids!=real).sum());return ids,info
def selftest(seed=231):
    import e55_run as R55,e57_syn_pass as SP,e59_u12 as U,e59_leak_probe as LP,gen_facts as G
    U.install();enc,w,tf=R55.build(SP.synth_args(seed,U.CELL),seed,read_apps={16,32,64,128},arms=['NAT']);ids=np.asarray(R55.streams(w,enc)['A'][0],np.int64);tk=LP.tk_load();t=_tok(tk);ch=w['chunks'];nch=len(ids)//CH;ap,miss,tot=LP.answer_positions(w,tk,nch);F=w['facts']
    insent=np.zeros(len(ids),bool);isent=np.zeros(len(ids),bool);isplace=np.zeros(len(ids),bool)
    for k in range(nch):
        for d in ap[k]:
            a,b=d['span'];insent[k*CH+a:k*CH+b]=True
            for p_ in d['name']:isent[k*CH+p_]=True
            for p_ in d['place']:isent[k*CH+p_]=True;isplace[k*CH+p_]=True
    ent=set(x for f in F for x in t(' '+f['P'])+t(' '+f['X'])+t(f['P'])+t(f['X']));P1={t(' '+f['P'])[0] for f in F};out={}
    for kind in KINDS:
        alt,info=build(w,ids,tk,kind,enc);out[kind]=alt;ch_=alt!=ids;assert alt.shape==ids.shape and not ch_[~insent].any(),(kind,'only fact-sentence tokens may change')
        if kind=='X1':assert not ch_.any()
        if kind=='X2':
            assert not ch_[insent&~isent].any() and ch_[isent].mean()>0.99 and not set(alt[isent].tolist())&ent,'X2: frames kept, names / places replaced by nouns that share no token with a real name / place'
            T=info['tables'];assert len(set(T['noun_name'].values())|set(T['noun_place'].values()))==2*len(F)
        if kind=='X3':
            assert not ch_[isent].any() and ch_[insent&~isent].mean()>0.9,'X3: names / places kept, frame replaced';assert not set(alt[insent&~isent].tolist())&set(t('\n\n'))
        if kind=='X4':
            assert not ch_[~isplace].any() and ch_[isplace].mean()>0.99 and not set(alt[isplace].tolist())&ent,'X4: only the places change, fake places share no token with a real place / name'
            T=info['tables'];assert len(set(T['fake_place'].values()))==len(F) and not {t(' '+v)[0] for v in T['fake_place'].values()}&P1 and not set(T['fake_place'].values())&set(G.fresh_places(w,enc,4))
        # same replacement of a fact in every chunk (X2 / X4)
        if kind=='X5':assert ch_[insent].mean()>0.9 and not set(alt[insent].tolist())&set(t('\n\n')) and (np.isin(alt[isent],list(ent)).mean()<0.02),'X5: whole sentences replaced by background tokens'
        if kind=='XN':assert np.array_equal(alt[~isent],out['X2'][~isent]) and (alt[isent]!=out['X2'][isent]).mean()>0.99 and not set(alt[isent].tolist())&(ent|set(out['X2'][isent].tolist())),'XN: the frames of X2, new nouns sharing no token with the first set'
        if kind=='XF':assert np.array_equal(alt[isent],out['X2'][isent]) and (alt[insent&~isent]!=ids[insent&~isent]).mean()>0.9,'XF: the nouns of X2, new frames'
        if kind=='XM':assert np.array_equal(alt[isent],out['XN'][isent]) and np.array_equal(alt[insent&~isent],out['XF'][insent&~isent]),'XM = new nouns of XN in the new frames of XF'
        if kind=='XL':
            assert np.array_equal(alt[isent],out['X2'][isent]) and (alt[insent&~isent]!=ids[insent&~isent]).mean()>0.9,'XL: the nouns of X2, new frames'
            bank={}      # fixed bank: one new frame (pre / mid / post tokens) per (writing frame, slot lengths), across chunks and facts
            for k in range(nch):
                fo={int(x['fact']):int(x['frame']) for x in ch[k]['sents']}
                for d in ap[k]:
                    a,b=d['span'];s1,s2=sorted([list(d['name']),list(d['place'])]);key=(fo[int(d['fact'])],s1[0]-a,s2[0]-s1[-1]-1,b-s2[-1]-1);base=k*CH
                    val=(tuple(alt[base+a:base+s1[0]]),tuple(alt[base+s1[-1]+1:base+s2[0]]),tuple(alt[base+s2[-1]+1:base+b]));assert bank.setdefault(key,val)==val,('XL: the same writing frame must get the same new frame',key)
            assert len(bank)<len([1 for k in range(nch) for d in ap[k]]),'XL: the bank must repeat'
        if kind=='XK':assert np.array_equal(alt[isent],out['XN'][isent]) and np.array_equal(alt[insent&~isent],out['XL'][insent&~isent]),'XK = new nouns of XN in the fixed frames of XL'
        if kind in ('X2','X4'):
            seen={}
            for k in range(nch):
                for d in ap[k]:
                    if d['place'][0]!=d['span'][0] and len(d['place'])==2:seen.setdefault(d['fact'],set()).add(tuple(alt[k*CH+p_] for p_ in d['place']))
            assert all(len(v)==1 for v in seen.values())
        print(f'  {kind}: changed tokens {info["changed_tokens"]} of {int(insent.sum())} fact-sentence tokens, rare fits {info["rare_fit"]}')
    k=5;d=ap[k][1];a,b=d['span']
    for kind in KINDS:print(f'  {kind}:',repr(tk.decode(out[kind][k*CH+a:k*CH+b].tolist())))
    print('  new-frame phrases checked against the 300 writing frames and the question frames:',novelty(),'| phrase lengths available pre / mid / post:',*[sorted(newframe_pools(tk)[n]) for n in ('pre','mid','post')])
    print('e59_forminfo selftest ok')
if __name__=='__main__':
    selftest(int(sys.argv[sys.argv.index('--seed')+1]) if '--seed' in sys.argv else 231)
