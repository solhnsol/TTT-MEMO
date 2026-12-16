import sys,re,collections,json
sys.path[:0]=['scripts/exp04_what_ttt_retains','scripts/exp07_write_ladder']
import gen_world_ctl as G0,frame_bank as FB
fr=G0.frame_bank('300',0,0,0)[0];P=FB.POOLS
res=[];fails=[]
for t in fr:
    d=[]
    for v in P['verb']:
        for adj in P['adj']:
            for n in P['noun']:
                core=f' {v} the {adj} {n}'
                i=t.find(core)
                if i<0:continue
                head=t[:i];tail=t[i+len(core):]
                adv=tail[1:-1] if tail!='.' else ''
                if tail!='.' and not (tail.startswith(' ') and tail.endswith('.') and adv in P['adv']):continue
                for l in P['lead']+['']:
                    for s in P['subj']:
                        if FB.compose(s,v,adj,n,adv,l)==t:d.append(dict(lead=l,subj=s,verb=v,adj=adj,noun=n,adv=adv))
    if len(d)>=1:res.append(d[0] if len(d)==1 else d)
    else:fails.append(t)
uni=sum(1 for x in res if isinstance(x,dict))
print('frames',len(fr),'decomposed',len(res),'unique',uni,'fail',len(fails));print(fails[:5])
json.dump([x if isinstance(x,dict) else x[0] for x in res],open(sys.argv[1],'w'))
used={k:collections.Counter(x[k] if isinstance(x,dict) else x[0][k] for x in res) for k in ('lead','subj','verb','adj','noun','adv')}
print({k:len(v) for k,v in used.items()}, 'lead empty',used['lead'][''],'adv empty',used['adv'][''])
