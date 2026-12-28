"""Paired runs. Write raw counts and summary to stdout."""
from pilot import evaluate,simulate
from statistics import mean
print('condition,seed,fraud,reviewed,baseline_hits,graph_hits')
for name,ctrl in [('linked',False),('no_link',True)]:
    counts=[]
    for seed in (23,24,25,26,27):
        db=simulate(seed=seed,no_link=ctrl)
        arms=evaluate(db)
        db.close()
        base,graph=arms['history']['test'],arms['history_plus_graph']['test']
        print(name,seed,base['fraud'],base['reviewed'],base['found'],graph['found'],sep=',')
        counts.append((base['found'],graph['found']))
    print('# means',name,*(mean(ns) for ns in zip(*counts)))
