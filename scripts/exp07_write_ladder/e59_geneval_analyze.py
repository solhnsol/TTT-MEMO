"""Summary of job 1372 'geneval' (CPU; new file; implementation thread 12/01; descriptive). Per arm (W0, NAT if present, P0s, P1s, P1d, L2, L2b, L2c, ISO1) and hint h: greedy exact-match rate (correct), other_read (another read fact's place), unexposed, extra, and binding = correct - other_read; mean over seeds with a 95% t interval and same-direction seeds; differences of each arm to the floor (NAT, else P0s).
  python e59_geneval_analyze.py --dir DIR"""
import sys,json,glob,numpy as np
try:
    from scipy import stats;tq=lambda df:stats.t.ppf(.975,df)
except ImportError:
    _T=[12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228];tq=lambda df:_T[df-1] if df<=len(_T) else 1.96
D=sys.argv[sys.argv.index('--dir')+1];R={int(f.split('_s')[-1].split('.')[0]):json.load(open(f)) for f in sorted(glob.glob(D+'/geneval_s*.json'))};SEEDS=sorted(R)
def tci(x):
    x=np.asarray(x,float);x=x[~np.isnan(x)]
    if len(x)<2:return f'{x.mean() if len(x) else float("nan"):6.3f}'
    m=x.mean();h=tq(len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return f'{m:6.3f} [{m-h:6.3f},{m+h:6.3f}] {int(max((x>0).sum(),(x<0).sum()))}/{len(x)}'
ARMS=['W0']+[a for a in ('NAT','P0s','P1s','P1d','L2','L2b','L2c','ISO1') if any(a in R[s]['arms'] for s in SEEDS)];FLOOR='NAT' if 'NAT' in ARMS else 'P0s'
def val(arm,s,h,k):
    r=R[s]['W0'] if arm=='W0' else R[s]['arms'].get(arm);d=(r or {}).get(str(h));return d['rates'][k] if d and d['rates'] else np.nan
print(f'1372 geneval: seeds {SEEDS}; arms {ARMS}; floor for differences = {FLOOR}')
for h in R[SEEDS[0]]['hints']:
    print(f'== hint {h} (first {h} gold tokens given)')
    for k in ('correct','other_read','binding','unexposed','extra','other'):print(f'  {k:10s}: '+' | '.join(f'{a} {tci([val(a,s,h,k) for s in SEEDS])}' for a in ARMS))
    print(f'  binding - {FLOOR}: '+' | '.join(f'{a} {tci([val(a,s,h,"binding")-val(FLOOR,s,h,"binding") for s in SEEDS])}' for a in ARMS if a not in ('W0',FLOOR)))
    print(f'  correct - {FLOOR}: '+' | '.join(f'{a} {tci([val(a,s,h,"correct")-val(FLOOR,s,h,"correct") for s in SEEDS])}' for a in ARMS if a not in ('W0',FLOOR)))
