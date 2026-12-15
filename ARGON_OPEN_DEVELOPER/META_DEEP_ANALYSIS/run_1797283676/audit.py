import os
import time
import json
import math
import sqlite3
import itertools
import traceback

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import meta
import core
import contract

from argon_live.programs import parse_program

ROOT = Path.cwd()
META = Path(os.environ["ARGON_META"])
SEED = 2026

print("===== LIVE ARCHIVE SNAPSHOT =====")

db = sqlite3.connect(
    (META/"live_archive.sqlite3").as_uri()+"?mode=ro",
    uri=True
)

db.execute("PRAGMA query_only=ON")

rows = [
    json.loads(r[0])
    for r in db.execute("""
        SELECT payload
        FROM labels
        WHERE ts >= ?
          AND resolved <= ?
        ORDER BY ts,symbol
    """, (time.time()-7*86400,time.time()))
]

db.close()

assert len(rows)>=500, "INSUFFICIENT_DATA"

cutoff = rows[int(len(rows)*0.70)]["ts"]

train = [
    r for r in rows
    if r["resolved_ts"] < cutoff
]

valid = [
    r for r in rows
    if r["ts"] >= cutoff
]

assert train and valid
assert max(r["resolved_ts"] for r in train) < cutoff

def span(data):
    return data[-1]["ts"]-data[0]["ts"]

def capacity(data):
    return 3*(math.floor(span(data)/300)+1)

print("TOTAL_LABELS:",len(rows))
print("TRAIN_LABELS:",len(train))
print("VALIDATION_LABELS:",len(valid))
print("TRAIN_SPAN_SECONDS:",round(span(train),2))
print("VALIDATION_SPAN_SECONDS:",round(span(valid),2))
print("TRAIN_TRADE_UPPER_BOUND:",capacity(train))
print("VALIDATION_TRADE_UPPER_BOUND:",capacity(valid))
print("CALIBRATION_MIN_TRADES:",20)

if capacity(valid)<20:
    print("WARNING: CALIBRATION_GATE_UNREACHABLE")

print("===== MATHEMATICAL PROGRAMS =====")

Xtrain = np.asarray(
    [r["features"] for r in train],dtype=float
)

Xvalid = np.asarray(
    [r["features"] for r in valid],dtype=float
)

programs,Vtrain = core.load_programs(Xtrain)

scales = np.maximum(
    np.median(np.abs(Vtrain),axis=0),
    1e-8
)

outputs = []

for source in programs:
    p = parse_program(source)
    v = np.asarray(p.evaluate(Xvalid),dtype=float)

    if v.ndim==0:
        v=np.full(len(Xvalid),float(v))

    assert v.shape==(len(Xvalid),)
    outputs.append(v)

Vvalid=np.column_stack(outputs)

mask=np.isfinite(Vvalid).all(axis=1)

valid=[r for r,ok in zip(valid,mask) if ok]
Vvalid=Vvalid[mask]

assert valid

Ztrain=core.encode(Vtrain,scales)
Zvalid=core.encode(Vvalid,scales)

symbols={
    s:i for i,s in enumerate(
        sorted({r["symbol"] for r in rows})
    )
}

core.write_data(
    ROOT/"train.tsv",train,Ztrain,symbols
)

core.write_data(
    ROOT/"validation.tsv",valid,Zvalid,symbols
)

train_data=contract.load_data(ROOT/"train.tsv")
valid_data=contract.load_data(ROOT/"validation.tsv")

print("VERIFIED_DSL_PROGRAMS:",len(programs))

diagnostics=[]

for i,source in enumerate(programs):

    saturation=float(
        np.mean(np.abs(Ztrain[:,i])>=100)
    )

    zero_rate=float(
        np.mean(Ztrain[:,i]==0)
    )

    diagnostics.append({
        "program":source,
        "scale":float(scales[i]),
        "saturation":saturation,
        "zero_rate":zero_rate
    })

Path("PROGRAM_DIAGNOSTICS.json").write_text(
    json.dumps(diagnostics,indent=2)
)

print("SATURATED_PROGRAMS:",sum(
    d["saturation"]>0.50 for d in diagnostics
))

print("NEAR_CONSTANT_ZERO_PROGRAMS:",sum(
    d["zero_rate"]>0.95 for d in diagnostics
))

print("===== ALL 27 RESEARCH ARCHITECTURES =====")

def evaluate(g):

    name="_".join(map(str,g))
    folder=ROOT/name
    folder.mkdir()

    source=folder/"research.jl"
    source.write_text(meta.render(g))

    try:
        model=meta.call_julia(
            source,
            ROOT/"train.tsv",
            SEED,
            folder/"JULIA.log"
        )

        if model is None:
            return {"genes":g,"status":"NO_MODEL"}

        tr=contract.score(train_data,model)
        va=contract.score(valid_data,model)

        code=core.generate_policy(model)

        proof=core.prove_policy(
            code,model,len(programs)
        )

        result={
            "genes":g,
            "model":model,
            "train":tr,
            "validation":va,
            "validation_per_trade":
                va["stress"]/va["trades"]
                if va["trades"] else None,
            "beats_no_trade":
                va["stress"]>0,
            "formal_pass":bool(proof),
            "qualified":bool(
                proof
                and contract.qualified(tr)
                and contract.qualified(va)
            ),
            "status":"COMPLETE"
        }

        (folder/"policy.py").write_text(code)

        (folder/"RESULT.json").write_text(
            json.dumps(result,indent=2)
        )

        return result

    except Exception as exc:
        (folder/"ERROR.log").write_text(
            traceback.format_exc()
        )

        return {
            "genes":g,
            "status":"ERROR",
            "error":str(exc)
        }

architectures=list(
    itertools.product(range(3),repeat=3)
)

results=[]

# Mevcut canlı finans motorunu zorlamamak için
# yalnızca iki eşzamanlı araştırma.
with ThreadPoolExecutor(max_workers=2) as pool:

    for result in pool.map(evaluate,architectures):

        results.append(result)

        if result["status"]=="COMPLETE":

            va=result["validation"]

            print(
                "ARCH",result["genes"],
                "STRESS",round(va["stress"],3),
                "TRADES",va["trades"],
                "PER_TRADE",
                result["validation_per_trade"],
                "PF",va["pf"],
                "QUALIFIED",result["qualified"],
                flush=True
            )

        else:
            print(result,flush=True)

        Path("ALL_RESULTS.json").write_text(
            json.dumps(results,indent=2)
        )

completed=[
    r for r in results
    if r["status"]=="COMPLETE"
]

ranked=sorted(
    completed,
    key=lambda r:r["validation"]["stress"],
    reverse=True
)

print("\n===== SAME DATA ARCHITECTURE RANKING =====")

for r in ranked:

    va=r["validation"]

    print(
        r["genes"],
        "TRAIN",round(r["train"]["stress"],3),
        "VALID",round(va["stress"],3),
        "TRADES",va["trades"],
        "PF",va["pf"],
        "BEST_REMOVED",
        round(va["best_removed"],3),
        "FORMAL",r["formal_pass"],
        "QUALIFIED",r["qualified"]
    )

summary={
    "architectures_tested":len(results),
    "completed":len(completed),
    "positive_stress":sum(
        r["validation"]["stress"]>0
        for r in completed
    ),
    "qualified":sum(
        r["qualified"] for r in completed
    ),
    "best_architecture":ranked[0]
        if ranked else None,
    "no_trade_baseline_bps":0,
    "validation_trade_upper_bound":capacity(valid),
    "production_modified":False,
    "real_orders":0
}

Path("DEEP_REPORT.json").write_text(
    json.dumps(summary,indent=2)
)

print("\n===== DEEP ANALYSIS REPORT =====")
print(json.dumps(summary,indent=2))

