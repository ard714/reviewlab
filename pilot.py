"""Synthetic transaction ranking experiment. Run python pilot.py from this folder."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
from collections import defaultdict
import argparse, json, math, random, sqlite3
from pathlib import Path

# Days are indexed from 0. Each synthetic payment is observed in a unique time slot.
SLOTS = 200
DELAY = 7
CAPACITY = 4  # 2% per day
SCHEMA = """
CREATE TABLE pay(id INTEGER PRIMARY KEY, buyer INTEGER, seller INTEGER,
                 device INTEGER, cents INTEGER);
CREATE INDEX device_time ON pay(device,id);
CREATE INDEX buyer_time ON pay(buyer,id);
CREATE TABLE outcome(id INTEGER PRIMARY KEY, available INTEGER, fraud INTEGER);
"""
# Strictly earlier payments only. No label or hidden simulation state enters scoring.
QUERY = """
WITH peers AS (
  SELECT p.buyer,p.seller FROM pay p
  WHERE p.device=:device AND p.id>=:start AND p.id<:now AND p.buyer<>:buyer
)
SELECT
 (SELECT COUNT(*) FROM pay WHERE buyer=:buyer AND id>=:start AND id<:now),
 (SELECT COUNT(*) FROM pay WHERE buyer=:buyer AND seller=:seller AND id>=:start AND id<:now),
 COUNT(DISTINCT buyer), COUNT(DISTINCT CASE WHEN seller=:seller THEN buyer END)
FROM peers
"""
def simulate(seed=23, days=120, shared=0.12, no_link=False):
    rng=random.Random(seed)
    controls=random.Random(seed+100000)
    db=sqlite3.connect(':memory:')
    db.executescript(SCHEMA)
    for i in range(days*SLOTS):
        day=i//SLOTS
        buyer=rng.randrange(1400)
        seller=rng.randrange(100)
        ring=rng.random()<0.035
        if ring:
            # Fresh cohorts rotate every 10 days. Shared devices also occur normally.
            k=rng.randrange(6)
            device=5000+6*(day//10)+k
            seller=(7*k+day//10)%100 if rng.random()<.65 else seller
        else:
            device=2000+buyer//6 if rng.random()<shared else buyer
        amount=round(100*rng.lognormvariate(3.9+.42*ring,.91))
        fraud=int(rng.random() < (.42 if ring else (.04 if amount>25000 else .006)))
        if no_link:
            # Regenerate device choices independently of ring membership.
            device=2000+buyer//6 if controls.random()<shared else buyer
        db.execute('INSERT INTO pay VALUES(?,?,?,?,?)',(i,buyer,seller,device,amount))
        db.execute('INSERT INTO outcome VALUES(?,?,?)',(i,i+SLOTS*DELAY,fraud))
    db.commit()
    return db

def features(db,i):
    buyer,seller,device,cents=db.execute('SELECT buyer,seller,device,cents FROM pay WHERE id=?',(i,)).fetchone()
    values=db.execute(QUERY,dict(buyer=buyer,seller=seller,device=device,start=i-SLOTS*7,now=i)).fetchone()
    return [math.log1p(cents),*values]

def evidence(db,i,limit=5):
    return [row[0] for row in db.execute("""
        SELECT p.id FROM pay p JOIN pay q ON p.device=q.device AND p.buyer<>q.buyer
        WHERE q.id=? AND p.id>=q.id-? AND p.id<q.id
        ORDER BY (p.seller=q.seller) DESC,p.id DESC LIMIT ?""",(i,7*SLOTS,limit))]

def split(db,lo,hi,asof):
    return db.execute('SELECT id,fraud FROM outcome WHERE id>=? AND id<? AND available<? ORDER BY id',
                      (lo*SLOTS,hi*SLOTS,asof*SLOTS)).fetchall()

def evaluate(db):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    # Lock the same configuration for both arms. No tuning on test labels.
    train=split(db,0,63,70)
    val=split(db,70,83,90)
    test=split(db,90,120,127)
    assert len(train)==63*SLOTS and len(val)==13*SLOTS and len(test)==30*SLOTS
    x={i:features(db,i) for i,y in train+val+test}
    out={}
    for name,n in [('history',3),('history_plus_graph',5)]:
        model=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=10,learning_rate=.08,
                l2_regularization=2,early_stopping=False,random_state=1)
        model.fit([x[i][:n] for i,y in train],[y for i,y in train])
        out[name]={}
        for phase,rows in [('validation',val),('test',test)]:
            pred=model.predict_proba([x[i][:n] for i,y in rows])[:,1]
            groups=defaultdict(list)
            for (i,y),score in zip(rows,pred):
                groups[i//SLOTS].append((float(score),i,y))
            reviewed=[r for g in groups.values() for r in sorted(g,key=lambda r:(-r[0],r[1]))[:CAPACITY]]
            hits=sum(r[2] for r in reviewed)
            total=sum(y for i,y in rows)
            out[name][phase]=dict(payments=len(rows),fraud=total,reviewed=len(reviewed),found=hits,
                precision=hits/len(reviewed),recall=hits/total if total else None,
                average_precision=float(average_precision_score([y for i,y in rows],pred)))
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=23)
    ap.add_argument('--shared',type=float,default=.12,help='Probability of normal household device use')
    ap.add_argument('--no-link',action='store_true',help='Break the link between ring membership and device use')
    ap.add_argument('--save',type=Path,help='Optional new JSON file')
    args=ap.parse_args()
    if not 0<=args.shared<=1: ap.error('shared must be between 0 and 1')
    db=simulate(args.seed,shared=args.shared,no_link=args.no_link)
    result=dict(seed=args.seed,shared=args.shared,no_link=args.no_link,synthetic=True,metrics=evaluate(db))
    data=json.dumps(result,indent=2)
    print(data)
    if args.save:
        with args.save.open('x') as f: f.write(data+'\n')
