import os
import json
import csv
import hashlib
import numpy as np
from pathlib import Path

D = Path(os.environ["DATA"])

T = np.loadtxt(D / "train.tsv", delimiter="\t")
V = np.loadtxt(D / "validation.tsv", delimiter="\t")

P = json.loads(
    (D / "PROGRAM_DIAGNOSTICS.json").read_text()
)

N = T.shape[1] - 7

assert T.shape[1] == V.shape[1]
assert N == len(P) == 30
assert np.isfinite(T).all()
assert np.isfinite(V).all()

T = T[np.argsort(T[:, 0], kind="stable")]
V = V[np.argsort(V[:, 0], kind="stable")]

assert T[:, 1].max() < V[:, 0].min(), \
    "TEMPORAL_LEAKAGE"

print("===== PREDICTIVE INTELLIGENCE =====")
print("TRAIN_ROWS:", len(T))
print("VALIDATION_ROWS:", len(V))
print("PROGRAMS:", N)
print("TEMPORAL_LEAKAGE: NONE_AT_SPLIT")

def ranks(x):
    _, inv, cnt = np.unique(
        x, return_inverse=True,
        return_counts=True
    )
    r = np.cumsum(cnt) - (cnt-1)/2
    return r[inv]

def auc(y, s):
    y = np.asarray(y, dtype=bool)
    a = int(y.sum())
    b = len(y)-a
    if not a or not b:
        return 0.5
    r = ranks(s)
    return float(
        (r[y].sum()-a*(a+1)/2)/(a*b)
    )

def corr(x, y):
    if np.std(x)<1e-12 or np.std(y)<1e-12:
        return 0.0
    return float(np.corrcoef(x,y)[0,1])

def pf(x):
    x = np.asarray(x)
    gain = x[x>0].sum()
    loss = -x[x<0].sum()
    return float(gain/loss) if loss>0 else None

def replay(data, pred):
    active = {}
    trades = []
    base = []
    symbols = []

    for i, row in enumerate(data):
        ts, due, sym = row[:3]

        active = {
            s:t for s,t in active.items()
            if t>ts
        }

        if sym in active or len(active)>=3:
            continue

        side = int(np.argmax(pred[i]))

        if pred[i,side]<=0:
            continue

        trades.append(float(row[5+side]))
        base.append(float(row[3+side]))
        symbols.append(int(sym))

        active[sym] = due

    x = np.asarray(trades)

    return {
        "trades":len(x),
        "base_net_bps":float(sum(base)),
        "stress_net_bps":float(x.sum()),
        "stress_mean_bps":float(x.mean()) if len(x) else 0,
        "win_rate":float((x>0).mean()) if len(x) else 0,
        "pf":pf(x),
        "best_removed":float(x.sum()-max(0,x.max())) if len(x) else 0,
        "symbols":len(set(symbols))
    }

def fit(A, B, j):
    x = A[:,7+j]
    z = B[:,7+j]

    mean = x.mean()
    std = max(x.std(),1e-9)

    x = np.clip((x-mean)/std,-10,10)
    z = np.clip((z-mean)/std,-10,10)

    X = np.column_stack([np.ones(len(x)),x])
    Z = np.column_stack([np.ones(len(z)),z])

    Y = A[:,5:7]

    beta = np.linalg.solve(
        X.T@X + np.diag([0.,10.]),
        X.T@Y
    )

    return Z@beta

def rates(A):
    return {
        "long":float((A[:,5]>0).mean()),
        "short":float((A[:,6]>0).mean()),
        "either":float(
            (A[:,5:7].max(axis=1)>0).mean()
        )
    }

print("\n===== MARKET OPPORTUNITIES =====")
print("TRAIN:",rates(T))
print("VALIDATION:",rates(V))

mid = V[len(V)//2,0]
halves = [V[:,0]<mid,V[:,0]>=mid]

cut = T[int(len(T)*0.75),0]
recent = T[T[:,0]>=cut]

print("RECENT_TRAIN_ROWS:",len(recent))

groups = {}

for j in range(N):
    key = hashlib.sha256(
        np.ascontiguousarray(T[:,7+j]).tobytes()
    ).hexdigest()

    groups.setdefault(key,[]).append(j+1)

print("\n===== PROGRAM DIVERSITY =====")
print("UNIQUE_TRAIN_OUTPUTS:",len(groups))

for g in groups.values():
    if len(g)>1:
        print("DUPLICATE_GROUP:",g)

results = []

print("\n===== INDIVIDUAL PROGRAM AUDIT =====")

for j in range(N):

    for mode, A in [
        ("FULL",T),
        ("RECENT",recent)
    ]:

        pred = fit(A,V,j)

        direction = (
            V[:,3]-V[:,4]
        )>0

        score = pred[:,0]-pred[:,1]

        long_auc = auc(V[:,5]>0,pred[:,0])
        short_auc = auc(V[:,6]>0,pred[:,1])
        dir_auc = auc(direction,score)

        baseline = np.repeat(
            A[:,5:7].mean(axis=0)[None,:],
            len(V),axis=0
        )

        m = replay(V,pred)
        bm = replay(V,baseline)

        h = [
            replay(V[k],pred[k])
            for k in halves
        ]

        r = {
            "program":j+1,
            "formula":P[j]["program"],
            "learning":mode,
            "train_rows":len(A),
            "direction_auc":dir_auc,
            "long_auc":long_auc,
            "short_auc":short_auc,
            "direction_corr":corr(
                score,V[:,3]-V[:,4]
            ),
            "half1_direction_auc":auc(
                direction[halves[0]],
                score[halves[0]]
            ),
            "half2_direction_auc":auc(
                direction[halves[1]],
                score[halves[1]]
            ),
            "half1_stress":h[0]["stress_net_bps"],
            "half2_stress":h[1]["stress_net_bps"],
            "baseline_stress":bm["stress_net_bps"],
            **m
        }

        r["beats_baseline"] = (
            m["stress_net_bps"] >
            bm["stress_net_bps"]
        )

        r["research_candidate"] = (
            m["trades"]>=20
            and m["base_net_bps"]>0
            and m["stress_net_bps"]>0
            and m["best_removed"]>0
            and h[0]["stress_net_bps"]>0
            and h[1]["stress_net_bps"]>0
            and r["beats_baseline"]
        )

        results.append(r)

        print(
            f"P{j+1:02d}",
            mode,
            f"DIR_AUC={dir_auc:.4f}",
            f"LONG_AUC={long_auc:.4f}",
            f"SHORT_AUC={short_auc:.4f}",
            f"TRADES={m['trades']}",
            f"STRESS={m['stress_net_bps']:+.3f}",
            f"CANDIDATE={r['research_candidate']}",
            flush=True
        )

ranked = sorted(
    results,
    key=lambda r:r["stress_net_bps"],
    reverse=True
)

predictive = sorted(
    results,
    key=lambda r:(
        r["long_auc"]+r["short_auc"]
    )/2,
    reverse=True
)

print("\n===== TOP 10 PREDICTIVE PROGRAMS =====")

for r in predictive[:10]:
    print(
        "PROGRAM",r["program"],
        r["learning"],
        "DIRECTION",round(r["direction_auc"],4),
        "LONG",round(r["long_auc"],4),
        "SHORT",round(r["short_auc"],4),
        "FORMULA",r["formula"]
    )

print("\n===== TOP 10 FINANCIAL RESULTS =====")

for r in ranked[:10]:
    print(
        "PROGRAM",r["program"],
        r["learning"],
        "NET",round(r["stress_net_bps"],3),
        "TRADES",r["trades"],
        "PF",r["pf"],
        "BEST_REMOVED",round(r["best_removed"],3)
    )

print("\n===== FULL VS RECENT LEARNING =====")

comparison = {}

for mode in ["FULL","RECENT"]:
    rr = [
        r for r in results
        if r["learning"]==mode
    ]

    comparison[mode] = {
        "mean_direction_auc":float(
            np.mean([r["direction_auc"] for r in rr])
        ),
        "mean_long_auc":float(
            np.mean([r["long_auc"] for r in rr])
        ),
        "mean_short_auc":float(
            np.mean([r["short_auc"] for r in rr])
        ),
        "positive_models":sum(
            r["stress_net_bps"]>0 for r in rr
        ),
        "active_models":sum(
            r["trades"]>0 for r in rr
        ),
        "research_candidates":sum(
            r["research_candidate"] for r in rr
        )
    }

    print(mode,comparison[mode])

capacity = 3*(
    int((V[-1,0]-V[0,0])/300)+1
)

report = {
    "programs":N,
    "experiments":len(results),
    "unique_train_outputs":len(groups),
    "validation_trade_upper_bound":capacity,
    "train_opportunities":rates(T),
    "validation_opportunities":rates(V),
    "comparison":comparison,
    "research_candidates":sum(
        r["research_candidate"] for r in results
    ),
    "best_predictive":predictive[0],
    "best_financial":ranked[0],
    "independent_final_test":False,
    "production_modified":False,
    "real_orders":0
}

Path("AUDIT_RESULTS.json").write_text(
    json.dumps(results,indent=2,allow_nan=False)
)

Path("FINAL_REPORT.json").write_text(
    json.dumps(report,indent=2,allow_nan=False)
)

with open("PROGRAM_RANKING.csv","w") as f:
    w = csv.DictWriter(
        f,fieldnames=list(ranked[0])
    )
    w.writeheader()
    w.writerows(ranked)

print("\n===== FINAL REPORT =====")
print(json.dumps(report,indent=2))

if capacity<20:
    print("WARNING: MINIMUM_TRADE_GATE_UNREACHABLE")

print("\nPRODUCTION_MODIFIED: FALSE")
print("REAL_ORDERS: 0")
