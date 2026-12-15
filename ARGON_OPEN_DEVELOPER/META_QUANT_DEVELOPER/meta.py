import ast
import hashlib
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOW = 5400
HORIZON = 300
EPISODES = 3
BASE = (0, 0, 0)  # objective, parent selection, proposal architecture

JULIA_HEAD = r'''
using Random
const Model = NTuple{5,Int}
function loadrows(path)
    rows = [parse.(Float64, split(x, '\t')) for x in eachline(path) if !isempty(strip(x))]
    isempty(rows) && error("EMPTY_DATA")
    return permutedims(hcat(rows...))
end
function score(data, m::Model)
    i,j,a,b,t = m
    active = Dict{Int,Float64}()
    n = 0; base = 0.0; stress = 0.0; gain = 0.0; loss = 0.0; best = 0.0
    for k in axes(data,1)
        ts = data[k,1]; due = data[k,2]; sym = Int(data[k,3])
        for s in collect(keys(active))
            if active[s] <= ts; delete!(active,s); end
        end
        if haskey(active,sym) || length(active)>=3; continue; end
        signal = a*data[k,7+i] + b*data[k,7+j]
        side = signal>=t ? 1 : signal<=-t ? -1 : 0
        if side==0; continue; end
        p = data[k,side==1 ? 4 : 5]; q = data[k,side==1 ? 6 : 7]
        n += 1; base += p; stress += q
        gain += max(q,0); loss += max(-q,0); best=max(best,q)
        active[sym]=due
    end
    return (;n,base,stress,gain,loss,best)
end
function immigrant(rng,D)::Model
    return (rand(rng,1:D),rand(rng,1:D),rand(rng,-3:3),rand(rng,-3:3),rand(rng,[5,10,20,30,50,75,100,150,200]))
end
function point(rng,m::Model,D)::Model
    v=collect(m); k=rand(rng,1:5)
    v[k]=k<=2 ? rand(rng,1:D) : k<=4 ? rand(rng,-3:3) : rand(rng,[5,10,20,30,50,75,100,150,200])
    return Tuple(v)
end
'''
OBJECTIVES = [
    'return r.stress - 10.0*max(0,20-r.n)',
    'return min(r.base,r.stress) - r.best - 0.25*r.loss - 10.0*max(0,20-r.n)',
    'return r.stress - 0.5*r.loss - 2.0*r.best - 5.0*max(0,20-r.n)'
]
PARENTS = [
    'return rand(rng,elite)',
    'pool = rand(rng,ranked[1:min(100,length(ranked))],4)\n    return pool[argmax([objective(archive[m]) for m in pool])]',
    'return rand(rng,ranked[1:min(80,length(ranked))])'
]
PROPOSALS = [
    'return point(rng,p,D)',
    'q=parent(rng,elite,ranked,archive)\n    child=ntuple(k->rand(rng,Bool) ? p[k] : q[k],5)\n    return point(rng,child,D)',
    'if rand(rng)<0.25; return immigrant(rng,D); end\n    return point(rng,point(rng,p,D),D)'
]
JULIA_TAIL = r'''
function main()
    train=loadrows(ARGS[1]); D=size(train,2)-7
    D>0 || error("NO_FEATURES")
    rng=MersenneTwister(parse(Int,ARGS[2]))
    pop=Model[immigrant(rng,D) for _ in 1:160]
    archive=Dict{Model,NamedTuple}()
    ranked=Model[]
    for gen in 1:20
        for m in unique(pop)
            if !haskey(archive,m); archive[m]=score(train,m); end
        end
        ranked=sort!(collect(keys(archive));by=m->(-objective(archive[m]),m))
        elite=ranked[1:min(24,length(ranked))]
        pop=copy(elite)
        while length(pop)<160
            p=parent(rng,elite,ranked,archive)
            push!(pop,propose(rng,p,D,elite,ranked,archive))
        end
        best=archive[first(ranked)]
        println("GEN ",gen," UNIQUE ",length(archive)," STRESS ",best.stress," TRADES ",best.n)
    end
    m=first(ranked); r=archive[m]
    if r.n==0; println("NO_SIGNAL"); return; end
    println("SELECTED\t",join(m,"\t"))
end
main()
'''

def render(g):
    o,p,m=map(int,g)
    assert all(0<=i<3 for i in (o,p,m))
    return (JULIA_HEAD + '\nfunction objective(r)\n    r.n==0 && return -1e15\n    '+OBJECTIVES[o]+'\nend\n'
        +'function parent(rng,elite,ranked,archive)\n    '+PARENTS[p]+'\nend\n'
        +'function propose(rng,p,D,elite,ranked,archive)::Model\n    '+PROPOSALS[m]+'\nend\n'+JULIA_TAIL)

def atomic(path,data):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)); tmp.replace(path)

def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def identity(g): return digest(render(g))[:16]

def log(event,**kw):
    row={'time':time.time(),'event':event,**kw}
    with (ROOT/'META_HISTORY.jsonl').open('a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)

def call_julia(path, data, seed, logfile):
    result=subprocess.run(['julia','--startup-file=no','--threads=2',str(path),str(data),str(seed)],capture_output=True,text=True,timeout=240)
    logfile.write_text(result.stdout+'\n'+result.stderr)
    if result.returncode: raise RuntimeError('JULIA_FAILED: '+result.stderr[-3000:])
    hits=[x for x in result.stdout.splitlines() if x.startswith('SELECTED\t')]
    if not hits: return None
    i,j,a,b,t=map(int,hits[-1].split('\t')[1:]); return (i-1,j-1,a,b,t)

def selftest():
    import tempfile
    assert len({identity((i,j,k)) for i in range(3) for j in range(3) for k in range(3)})==27
    with tempfile.TemporaryDirectory() as d:
        d=Path(d); data=d/'synthetic.tsv'
        # Synthetic verification only, not evidence of financial performance.
        data.write_text(''.join(f'{i*301}\t{i*301+300}\t1\t10\t-20\t6\t-24\t20\t-10\n' for i in range(30)))
        for g in [(0,0,0),(1,1,1),(2,2,2)]:
            src=d/'search.jl'; src.write_text(render(g))
            model=call_julia(src,data,42,d/'julia.log')
            assert model is not None and model[0] in (0,1) and model[1] in (0,1),model
            print('JULIA_ARCHITECTURE_SELFTEST',g,model,flush=True)
    print('META_SELFTEST_PASS',flush=True)

def open_store():
    db=sqlite3.connect(ROOT/'live_archive.sqlite3')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE IF NOT EXISTS labels(symbol TEXT, ts REAL, resolved REAL, payload TEXT, PRIMARY KEY(symbol,ts))')
    return db

def ingest(db,core):
    rows=core.read_labels()
    fields=('symbol','ts','resolved_ts','features','long_base_bps','short_base_bps','long_stress_bps','short_stress_bps')
    with db:
        db.executemany('INSERT OR IGNORE INTO labels VALUES(?,?,?,?)',((r['symbol'],r['ts'],r['resolved_ts'],json.dumps({k:r[k] for k in fields},allow_nan=False)) for r in rows))
    return len(rows)

def read_rows(db,start,end):
    return [json.loads(x[0]) for x in db.execute('SELECT payload FROM labels WHERE ts>=? AND ts<? ORDER BY ts,symbol',(start,end))]

def prepare(rows,core,np):
    cutoff=rows[int(len(rows)*.70)]['ts']
    train=[i for i,r in enumerate(rows) if r['resolved_ts']<cutoff]
    val=[i for i,r in enumerate(rows) if r['ts']>=cutoff]
    if len(train)<200 or len(val)<100: return None
    programs,V=core.load_programs(np.asarray([r['features'] for r in rows],dtype=float))
    scales=np.maximum(np.median(np.abs(V[train]),axis=0),1e-8)
    Z=core.encode(V,scales)
    syms={s:i for i,s in enumerate(sorted({r['symbol'] for r in rows}))}
    for name,idx in [('train.tsv',train),('validation.tsv',val)]:
        core.write_data(ROOT/name,[rows[i] for i in idx],Z[idx],syms)
    return programs,scales.tolist(),len(train),len(val)

def build(g,job,prepared,seed,core,sup,contract):
    job.mkdir(parents=True); programs,scales,*_=prepared
    src=job/'research.jl'; source=render(g)
    if job.name=='champion':
        active=(ROOT/'ACTIVE_RESEARCH.jl').read_text()
        if active!=source: raise RuntimeError('ACTIVE_SOURCE_MISMATCH')
        source=active
    src.write_text(source)
    model=call_julia(src,ROOT/'train.tsv',seed,job/'JULIA.log')
    if model is None: raise RuntimeError('NO_MODEL')
    julia_model=tuple(model)
    parent={'model':model,'programs':programs,'scales':scales}
    magpie_error=None
    try:
        model,tr,va=sup.magpie_search(job,parent)
    except Exception as exc:
        # No claim of MAGPIE success on fallback; Julia candidate remains testable.
        magpie_error=repr(exc)
        log('MAGPIE_FAILED_FALLBACK_JULIA',error=magpie_error)
        tr=contract.score(contract.load_data(ROOT/'train.tsv'),model)
        va=contract.score(contract.load_data(ROOT/'validation.tsv'),model)
    seen=set()
    archive=job/'MAGPIE_CANDIDATES.jsonl'
    if archive.exists():
        for line in archive.read_text().splitlines():
            try: seen.add(contract.extract_model(json.loads(line)['source'],len(programs)))
            except (ValueError,KeyError,SyntaxError,TypeError): continue
    code=sup.prove_and_repair(job,model,len(programs))
    # Restrict executable code to the known, verified policy grammar.
    if ast.dump(ast.parse(code))!=ast.dump(ast.parse(core.generate_policy(model))):
        raise RuntimeError('POLICY_OUTSIDE_CANONICAL_GRAMMAR')
    assert core.prove_policy(code,model,len(programs))
    (job/'policy.py').write_text(code)
    meta={'architecture':list(g),'architecture_id':identity(g),'source_sha256':digest(source),'model':list(model),'programs':programs,'scales':scales,'training':tr,'calibration':va,'calibration_pass':contract.qualified(tr) and contract.qualified(va),'magpie_error':magpie_error,'magpie_valid_distinct_models':len(seen),'magpie_selected_change':tuple(model)!=julia_model,'policy_sha256':digest(code),'path':str(job)}
    atomic(job/'metadata.json',meta)
    log('RESEARCH_CODE_BUILT',architecture=identity(g),genes=list(g),calibration=va,calibration_pass=meta['calibration_pass'],magpie_valid_distinct_models=len(seen),magpie_selected_change=tuple(model)!=julia_model)
    return meta

def gate(m):
    pf=m.get('stress_profit_factor')
    return (m.get('trades',0)>=30 and m.get('markets',0)>=3 and m['base_net_usdt']>0 and m['stress_net_usdt']>0 and pf is not None and pf>1.2 and m.get('best_removed_stress_usdt',0)>0)

def choose(state):
    g=tuple(state['champion']); trials=state['trials']
    variants=[tuple(v if j==i else g[j] for j in range(3)) for i in range(3) for v in range(3) if v!=g[i]]
    # Persistent exploration: least-tried neighbors first, outcomes break ties.
    return list(min(variants,key=lambda x:(trials.get(identity(x),{}).get('attempts',0),-trials.get(identity(x),{}).get('wins',0),identity(x))))

def update_attempt(state,g,win=False):
    record=state['trials'].setdefault(identity(g),{'attempts':0,'wins':0})
    record['attempts']+=1; record['wins']+=int(win)

def main():
    import numpy as np
    import core
    import supervisor as sup
    import contract
    statepath=ROOT/'META_STATE.json'; pendingpath=ROOT/'PENDING.json'
    state=json.loads(statepath.read_text()) if statepath.exists() else {'champion':list(BASE),'challenger':None,'wins':0,'trials':{},'next_start':0,'last_research_ts':0}
    db=open_store()
    while True:
        try:
            live=ingest(db,core)
            active=ROOT/'ACTIVE_RESEARCH.jl'
            if not active.exists() or active.read_text()!=render(state['champion']):
                tmp=active.with_suffix('.tmp'); tmp.write_text(render(state['champion'])); tmp.replace(active)
            if pendingpath.exists():
                pending=json.loads(pendingpath.read_text())
                if state.get('last_episode')==pending['id']:
                    pendingpath.unlink(); continue
                start,end=pending['start'],pending['end']
                fresh=read_rows(db,start,end)
                metrics=[]
                for m in pending['arms']:
                    code=(Path(m['path'])/'policy.py').read_text()
                    if digest(code)!=m['policy_sha256']: raise RuntimeError('FROZEN_POLICY_CHANGED')
                    metrics.append(core.forward_score(fresh,m,code))
                complete=time.time()>=end+HORIZON+120
                win=bool(complete and pending['arms'][1]['calibration_pass'] and gate(metrics[1]) and metrics[1]['stress_net_usdt']>metrics[0]['stress_net_usdt'])
                status={'stage':'FORWARD','live_labels':live,'fresh_labels':len(fresh),'champion':identity(state['champion']),'challenger':identity(state['challenger']),'matched_wins':state['wins'],'window_end':end,'complete':complete,'metrics':{'champion':metrics[0],'challenger':metrics[1]},'real_orders':0,'mode':'MATURED_LIVE_LABEL_SIMULATION'}
                atomic(ROOT/'CURRENT_STATUS.json',status); print(json.dumps(status),flush=True)
                if complete:
                    # Idempotent episode commit after restart.
                    episode=pending['id']
                    atomic(Path(pending['path'])/'FORWARD_RESULT.json',status)
                    if state.get('last_episode')!=episode:
                        update_attempt(state,state['challenger'],win)
                        state['wins']=state['wins']+1 if win else 0
                        state['next_start']=end+HORIZON+120
                        state['last_episode']=episode
                        if state['wins']>=EPISODES:
                            state['champion']=state['challenger']; state['challenger']=None; state['wins']=0
                            log('RESEARCH_ARCHITECTURE_PROMOTION_GATE_MET',champion=identity(state['champion']))
                        elif not win:
                            state['challenger']=None
                        atomic(statepath,state)
                    pendingpath.unlink()
                time.sleep(30); continue
            rows=read_rows(db,time.time()-7*86400,time.time())
            if len(rows)<500 or time.time()<state['next_start']:
                log('INSUFFICIENT_NEW_DATA',labels=len(rows)); time.sleep(30); continue
            newest=rows[-1]['ts']
            if newest < state['last_research_ts']+300:
                time.sleep(30); continue
            prepared=prepare(rows,core,np)
            if prepared is None:
                log('INSUFFICIENT_PURGED_SPLIT',labels=len(rows)); time.sleep(30); continue
            if state['challenger'] is None: state['challenger']=choose(state)
            atomic(statepath,state)
            job=ROOT/'cycles'/str(time.time_ns()); job.mkdir()
            seed=random.SystemRandom().randrange(1,2**31)
            log('META_SOURCE_RESEARCH',champion=identity(state['champion']),challenger=identity(state['challenger']),train=prepared[2],calibration=prepared[3])
            state['last_research_ts']=newest
            try:
                champion=build(state['champion'],job/'champion',prepared,seed,core,sup,contract)
            except Exception as exc:
                atomic(statepath,state); log('CHAMPION_BUILD_FAILED',error=repr(exc)); traceback.print_exc(); time.sleep(30); continue
            try:
                challenger=build(state['challenger'],job/'challenger',prepared,seed,core,sup,contract)
            except Exception as exc:
                log('CHALLENGER_BUILD_REJECTED',error=repr(exc)); traceback.print_exc()
                update_attempt(state,state['challenger']); state['challenger']=None; state['wins']=0
                atomic(statepath,state); time.sleep(30); continue
            arms=[champion,challenger]
            if not arms[1]['calibration_pass']:
                update_attempt(state,state['challenger']); state['challenger']=None; state['wins']=0
                atomic(statepath,state)
                atomic(ROOT/'CURRENT_STATUS.json',{'stage':'CALIBRATION_REJECTED','arms':arms,'real_orders':0})
                log('CHALLENGER_CALIBRATION_REJECTED'); continue
            start=time.time(); pending={'id':job.name,'path':str(job),'start':start,'end':start+WINDOW,'arms':arms}
            atomic(pendingpath,pending); atomic(statepath,state)
            log('MATCHED_FORWARD_FROZEN',start=start,end=start+WINDOW)
        except KeyboardInterrupt: break
        except Exception:
            traceback.print_exc(); time.sleep(60)
    db.close()

if __name__=='__main__':
    if '--self-test' in sys.argv: selftest()
    else: main()
