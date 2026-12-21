"""Analysis of job 1395 'qwen_hideread_fq' (Qwen3-4B x FictionalQA, first context chunk hidden; CPU; NEW file; implementation thread 12/21; descriptive, no threshold).
= e59_qwen_hideread_analyze.py (job 1393) loaded with textual changes: worlds 211-218, directory experiments/exp09_qwen_ttt/hideread_fq, the E2E values in brackets = E2E x FQA job 1391 (fqctx_summary.txt: matched binding / pair cells V3F / V2F x R8b / R8c, read O / read B / write@O / write@B / C6 / C4 under the U12 names B = V3F / R8b, O = V2F / R8c; first chunk hidden there), arms W0, NAT, V2F, V3F, ISO1.
Added at the end: R8c - R8b per write arm (NAT, V2F, V3F, ISO1) for matched binding (hidden first chunk = main, plain) and pair D - W0, seed t-CI + fact-cluster bootstrap, next to E2E x FQA (1391: V0F / V2F / V3F / ISO1).
  python3 e59_qwen_hideread_fq_analyze.py [--dir experiments/exp09_qwen_ttt/hideread_fq] [--seeds 211,...] [--out FILE]"""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
E2EFQ=("E2E={'bind':{('V3F','R8b'):1.274,('V3F','R8c'):12.195,('V2F','R8b'):2.012,('V2F','R8c'):12.711,'read O':10.699,'read B':-10.921,'write@O':0.517,'write@B':-0.739,'C6':-0.222,'C4':-0.111},\n"
       "     'pair':{('V3F','R8b'):1.260,('V3F','R8c'):1.539,('V2F','R8b'):2.010,('V2F','R8c'):2.082,'read O':0.071,'read B':-0.279,'write@O':0.543,'write@B':-0.750,'C6':-0.208,'C4':-0.104}}")
PATCHES=(("D=g('--dir','experiments/exp09_qwen_ttt/hideread');SL=[int(x) for x in g('--seeds','231,232,233,234,235,236,237,238').split(',')]","D=g('--dir','experiments/exp09_qwen_ttt/hideread_fq');SL=[int(x) for x in g('--seeds','211,212,213,214,215,216,217,218').split(',')]"),
         ("ARMS=('W0','NAT','V2F','V3F');","ARMS=('W0','NAT','V2F','V3F','ISO1');"),
         ("E2E={'bind':{('V3F','R8b'):5.766,('V3F','R8c'):5.897,('V2F','R8b'):0.890,('V2F','R8c'):11.509,'read O':10.618,'read B':-0.131,'write@O':5.612,'write@B':4.875,'C6':10.487,'C4':5.243},\n     'pair':{('V3F','R8b'):5.810,('V3F','R8c'):1.846,('V2F','R8b'):0.900,('V2F','R8c'):3.774,'read O':2.874,'read B':3.964,'write@O':1.928,'write@B':4.910,'C6':6.838,'C4':3.419}}",E2EFQ),
         ("pr(f'JOB 1393 qwen_hideread: Qwen3-4B U12 Write x Read reduced 2 x 2 with the first context chunk hidden (R8cH / R8bH). Seeds {SL}. E2E U12 values (job 1387, 8 seeds) in brackets.')",
          "pr(f'JOB 1395 qwen_hideread_fq: Qwen3-4B x FictionalQA Write x Read reduced 2 x 2 with the first context chunk hidden (R8cH / R8bH). Worlds {SL}. E2E x FQA values (job 1391, 8 worlds, fqctx_summary.txt) in brackets.')"),
         ("if OUT:open(OUT,'w').write('\\n'.join(L)+'\\n')","pass"),
         ("""for x in ARMS:pr(f'  {x:4s} '+' | '.join(f'{k} {max(H[(x,s)]["repro_max_abs"][k] for s in SL):.3g}' for k in ('R8c','R8b','P2','P2b'))+'   per seed R8c: '+' '.join(f'{s}:{H[(x,s)]["repro_max_abs"]["R8c"]:.2g}' for s in SL))""",
          """for x in ARMS:pr(f'  {x:4s} '+' | '.join((f'{k} {max(H[(x,s)]["repro_max_abs"][k] for s in SL):.3g}' if all(k in H[(x,s)]["repro_max_abs"] for s in SL) else f'{k} not stored') for k in ('R8c','R8b','P2','P2b')))"""),
         ("for x in ('NAT','V2F','V3F')))","for x in ('NAT','V2F','V3F','ISO1')))"))
def main():
    src=open(HERE/'e59_qwen_hideread_analyze.py').read()
    for old,new in PATCHES:assert src.count(old)==1,('e59_qwen_hideread_analyze.py changed: patch point gone',old[:60]);src=src.replace(old,new)
    g={'__name__':'e59_qwen_hideread_fq_analyze','__file__':str(HERE/'e59_qwen_hideread_analyze.py')};exec(compile(src,str(HERE/'e59_qwen_hideread_analyze.py'),'exec'),g)
    pr,line,qb,qp,SL=g['pr'],g['line'],g['qb'],g['qp'],g['SL']
    E2ERD={'bind':{'NAT':2.056-0.426,'V2F':12.711-2.012,'V3F':12.195-1.274,'ISO1':11.031-2.270},'pair':{'NAT':0.386-0.412,'V2F':2.082-2.010,'V3F':1.539-1.260,'ISO1':2.047-2.258}}
    pr('\n== R8c - R8b per write arm (Original-type context minus background-only context; arm - W0 in the same read). E2E x FQA (1391; NAT = V0F) in brackets')
    for lab,F,met in (('matched binding, first chunk hidden (MAIN)',qb('H'),'bind'),('matched binding, plain (first chunk visible)',qb('P'),'bind'),('pair D - W0 (first chunk hidden)',qp,'pair')):
        pr(f'  -- {lab}')
        for x in ('NAT','V2F','V3F','ISO1'):pr(line(f'{x}: R8c - R8b',lambda s,x=x:F(x,'R8c',s)-F(x,'R8b',s))+f'   [E2E {E2ERD[met][x]:.3f}]')
    pr('  -- R8c and R8b levels, matched binding first chunk hidden')
    for x in ('NAT','V2F','V3F','ISO1'):
        for ctx in ('R8c','R8b'):pr(line(f'{x} @ {ctx}',lambda s,x=x,ctx=ctx:qb('H')(x,ctx,s)))
    OUT=g['OUT']
    if OUT:open(OUT,'w').write('\n'.join(g['L'])+'\n')
if __name__=='__main__':main()
