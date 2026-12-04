"""Altered token streams for the form / information split (job 1374 'forminfo' = E59 [S0303-FORMINFO-R1], Hans 12/03 KST, X5 dropped; NEW file; implementation thread 12/03; EXPLORATORY). The real U12 stream is never changed: an altered stream has the SAME length and the same token positions, only tokens inside fact-sentence spans differ. e59_grid.py computes the CLEAN base stream of the cells X2 / X3 / X4 on the altered tokens, so that a writing fact sees the other 31 facts' sentences in their altered form (its own sentence and the background are the real ones; under the clean rule the background states do not depend on any sentence, so they are identical to V2's).
  X1  the real stream (must reproduce V2).
  X2  FORM ONLY: the frame tokens of every fact sentence stay; the name and the place of fact f are replaced by two fixed lowercase animal / plant nouns (2 tokens each with a leading space; one noun per name and per place, the same in every chunk; no token shared with any real name or place, none occurs in the stream).
  X3  INFORMATION ONLY: the name and place tokens stay where they are; every other token of the sentence (the frame, punctuation included) is replaced by a contiguous run of BACKGROUND tokens of the same stream taken from a chunk more than 16 chunks away (seeded per chunk and fact; separators skipped), so that no sentence frame is left.
  X4  FIRST-TOKEN OVERLAP REMOVED: frame and name stay; the place of fact f is replaced by a fixed fake place of the same generator class (same in every chunk) that shares NO token with any real place or name (so no first-token overlap), is not a never-exposed read candidate and never occurs in the stream.
Rare case (16 of 4096 sentences per seed): an entity at the very start of a sentence has no leading space and may have 3 tokens; the replacement then uses its tokenisation without the leading space when the length fits, else the leading-space tokens cut / padded (last token repeated) to the original length.
  X5  NEITHER (job 1375, Hans 12/04): every token of the sentence, names and places included, is replaced by a contiguous run of background tokens (the X3 rule applied to the whole span): something unrelated sits where the other facts were.
  build(world, ids, tk, kind, enc=None) -> (alt ids np.int64, info dict) ; python3 e59_forminfo.py --selftest [--seed 231]"""
import sys,pathlib,random
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for p in (HERE,HERE/'e57',ROOT/'scripts/exp04_what_ttt_retains',ROOT/'scripts/exp05_write_dynamics'):sys.path.insert(0,str(p))
CH=1024;KINDS=('X1','X2','X3','X4','X5')
NOUNS="""sparrow badger heron thistle bramble nettle juniper hemlock walnut turnip parsnip radish marigold primrose foxglove lavender mackerel herring pheasant partridge weasel hedgehog squirrel magpie cuckoo starling beetle cricket hornet mussel oyster lobster salmon otter stoat ferret raven falcon kestrel buzzard plover curlew lapwing thrush linnet wagtail acorn chestnut hazel willow poplar sycamore hawthorn bracken heather clover sorrel fennel parsley barley millet mustard quince damson gooseberry bilberry mulberry cabbage celery lettuce spinach garlic rhubarb pumpkin cucumber tulip daffodil bluebell cowslip buttercup dandelion honeysuckle jasmine peony poppy violet orchid lilac magnolia hyacinth crocus snowdrop carnation geranium mole vole shrew newt toad adder viper lizard tortoise pigeon gander gosling cygnet rooster pullet heifer bullock donkey pony mare stallion terrier spaniel mastiff tabby kitten moth gnat wasp midge earwig weevil aphid slug snail limpet whelk cockle prawn shrimp trout perch pike carp bream minnow eel dolphin porpoise walrus seal gull tern puffin gannet cormorant osprey harrier owl owlet swallow swift martin wren robin finch bunting pipit lark dove rook jackdaw crow jay moss lichen fern ivy holly yew larch spruce cedar birch alder aspen maple laurel myrtle privet rowan elm beech oak reed rush sedge mint sage thyme dill chive leek onion carrot beet turnip marrow gourd melon plum pear cherry apricot peach fig grape currant bramble sloe hop flax hemp rye oat wheat vetch lupin teasel burdock yarrow tansy comfrey mallow campion speedwell saxifrage celandine anemone columbine larkspur lupine nasturtium petunia begonia fuchsia dahlia zinnia aster""".split()
def _tok(tk):return lambda t:tk.encode(t,add_special_tokens=False).ids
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
    L=world['place_len'];enc=enc or (lambda s:t(s))
    used={f['P'] for f in F}|{f['P'] for f in world.get('names',{}).get('facts',[])}|{f['P'] for f in world.get('decoy',{}).get('facts',[])}|set(world.get('unexposed',[]))|set(G.fresh_places(world,enc,4))
    cls=[c for c in sorted({x+y for x in G.PL_PREX for y in G.PL_SUFX}-used) if len(t(' '+c))==L and not set(t(' '+c)+t(c))&ent and tuple(t(' '+c)) not in bigr]
    assert len(cls)>=len(F),('too few fake places for X4',len(cls));r=random.Random(f'E59forminfo|X4|{seed}');r.shuffle(cls)
    byfirst={}
    for c in cls:byfirst.setdefault(t(' '+c)[0],[]).append(c)
    fake=[]
    while len(fake)<len(F):                      # round-robin over first tokens: as many distinct first tokens as the class allows
        for k_ in sorted(byfirst):
            if byfirst[k_] and len(fake)<len(F):fake.append(byfirst[k_].pop())
    fake_place={int(f['id']):fake[i] for i,f in enumerate(F)}
    return dict(noun_name=noun_name,noun_place=noun_place,fake_place=fake_place)
def _fit(t,word,orig_len,leading):
    v=t((' ' if leading else '')+word)
    if len(v)==orig_len:return v
    v=t(' '+word);return (v+[v[-1]]*orig_len)[:orig_len]
def build(world,ids,tk,kind,enc=None):
    import e59_leak_probe as LP
    assert kind in KINDS,kind;ids=np.array(ids,dtype=np.int64,copy=True);ch=world['chunks'];nch=len(ids)//CH;t=_tok(tk);info=dict(kind=kind,changed_tokens=0,sentences=0,rare_fit=0)
    if kind=='X1':return ids,info
    ap,miss,tot=LP.answer_positions(world,tk,nch);assert miss==0;T=tables(world,ids,tk,enc);info['tables']=T;seed=world['seed'];real=ids.copy()
    sep=set(t('\n\n'));bg=[]
    for k in range(nch):
        m=np.ones(CH,bool)
        for x in ch[k]['sents']:m[int(x['start']):int(x['end'])]=False
        c=real[k*CH:(k+1)*CH];bg.append(np.asarray([int(v) for v in c[m] if int(v) not in sep],np.int64))
    for k in range(nch):
        for d in ap[k]:
            f=int(d['fact']);a,b=d['span'];base=k*CH;info['sentences']+=1
            def put(pos,word):
                lead=pos[0]!=a;v=_fit(t,word,len(pos),lead)
                if len(pos)!=2 or not lead:info['rare_fit']+=1
                for p_,v_ in zip(pos,v):ids[base+p_]=v_
            if kind=='X2':put(d['name'],T['noun_name'][f]);put(d['place'],T['noun_place'][f])
            elif kind=='X4':put(d['place'],T['fake_place'][f])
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
        if kind in ('X2','X4'):
            seen={}
            for k in range(nch):
                for d in ap[k]:
                    if d['place'][0]!=d['span'][0] and len(d['place'])==2:seen.setdefault(d['fact'],set()).add(tuple(alt[k*CH+p_] for p_ in d['place']))
            assert all(len(v)==1 for v in seen.values())
        print(f'  {kind}: changed tokens {info["changed_tokens"]} of {int(insent.sum())} fact-sentence tokens, rare fits {info["rare_fit"]}')
    k=5;d=ap[k][1];a,b=d['span']
    for kind in KINDS:print(f'  {kind}:',repr(tk.decode(out[kind][k*CH+a:k*CH+b].tolist())))
    print('e59_forminfo selftest ok')
if __name__=='__main__':
    selftest(int(sys.argv[sys.argv.index('--seed')+1]) if '--seed' in sys.argv else 231)
