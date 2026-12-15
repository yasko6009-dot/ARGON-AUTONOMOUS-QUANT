#!/usr/bin/env python3
"""Read-only market research; generates bounded strategy source, never sends orders."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, importlib.util, itertools, json, math, shutil, sqlite3, subprocess, sys, time, fcntl
from pathlib import Path
import numpy as np

HOME=Path.home(); ROOT=HOME/'ARGON_OPEN_DEVELOPER'; SRC=HOME/'ARGON_AUTONOMOUS_QUANT'
DB=ROOT/'META_QUANT_DEVELOPER/live_archive.sqlite3'
DIAG=ROOT/'META_DEEP_ANALYSIS/run_1797283676/PROGRAM_DIAGNOSTICS.json'
OUT=ROOT/'DETERMINISTIC_V1'; HORIZON=300; FOLD=900; HOLD=21600
MIN_TRADES=20; MAX_POS=3; MARGINS=(0,5,10); LOOKBACKS=(0,3600,1800)
# Policy uses integer milli-bps. Zero or negative edge never opens a position.
POLICY='''def decide(long_edge, short_edge):\n    if long_edge >= THRESHOLD and long_edge >= short_edge:\n        return 1\n    if short_edge >= THRESHOLD and short_edge > long_edge:\n        return -1\n    return 0\n'''

def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,sort_keys=True)); tmp.replace(path)
def log(event,**kw): print(json.dumps({'event':event,**kw},allow_nan=False),flush=True)
def digest(x): return hashlib.sha256(x).hexdigest()
def snapshot():
    now=time.time()
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=10) as db:
        db.execute('PRAGMA query_only=ON')
        records=db.execute('SELECT symbol,ts,resolved,payload FROM labels WHERE resolved<=? ORDER BY ts,symbol',(now,)).fetchall()
    if not records: raise RuntimeError('NO_RESOLVED_LABELS')
    R=[json.loads(r[3]) for r in records]
    T=np.array([r['ts'] for r in R],float); D=np.array([r['resolved_ts'] for r in R],float)
    S=np.array([r['symbol'] for r in R]); X=np.array([r['features'] for r in R],float)
    Y=np.array([[r['long_stress_bps'],r['short_stress_bps']] for r in R],float)
    B=np.array([[r['long_base_bps'],r['short_base_bps']] for r in R],float)
    if X.ndim!=2 or not all(np.isfinite(a).all() for a in (X,T,D,Y,B)): raise RuntimeError('INVALID_NUMERIC_DATA')
    if np.any(D<T) or np.any(D>now) or np.any(Y>B+1e-7) or np.any(np.diff(T)<0): raise RuntimeError('LABEL_CONTRACT_FAILED')
    if any(s!=r['symbol'] or abs(t-r['ts'])>1e-6 or abs(d-r['resolved_ts'])>1e-6 for (s,t,d,_),r in zip(records,R)): raise RuntimeError('SQL_PAYLOAD_MISMATCH')
    return T,D,S,X,Y,B,now

def programs(X,sources):
    sys.path.insert(0,str(SRC))
    from argon_live.programs import parse_program
    out=[]
    for source in sources:
        v=np.asarray(parse_program(source).evaluate(X),float)
        if v.ndim==0: v=np.full(len(X),float(v))
        if v.shape!=(len(X),) or not np.isfinite(v).all(): raise RuntimeError('INVALID_PROGRAM_OUTPUT')
        out.append(v)
    return np.column_stack(out) if out else np.empty((len(X),0))

def design(Z,mu,sd,nonlinear):
    U=np.clip((Z-mu)/sd,-8,8)
    if nonlinear: U=np.column_stack((U,U**2,np.abs(U),np.tanh(U)))
    return np.column_stack((np.ones(len(U)),U))

def train(F,Y,mask,nonlinear,reg):
    A=F[mask]; mu=A.mean(0); sd=np.maximum(A.std(0),1e-8)
    # Fit directional component and joint friction independently.
    U=design(A,mu,sd,nonlinear); y=Y[mask]
    target=np.column_stack(((y[:,0]-y[:,1])/2,-(y[:,0]+y[:,1])/2))
    penalty=np.eye(U.shape[1])*reg; penalty[0,0]=0
    w=np.linalg.solve(U.T@U+penalty,U.T@target)
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=w.tolist(),nonlinear=nonlinear)

def predict(F,m):
    z=design(F,np.array(m['mu']),np.array(m['sd']),m['nonlinear'])@np.array(m['w'])
    if not np.isfinite(z).all(): raise RuntimeError('NONFINITE_PREDICTION')
    movement=z[:,0]; friction=np.maximum(z[:,1],0)
    return np.rint(np.clip(np.column_stack((movement-friction,-movement-friction)),-1e6,1e6)*1000).astype(np.int64)

def decisions(P,margin):
    threshold=max(1,margin*1000)
    l,s=P.T
    return np.where((l>=threshold)&(l>=s),1,np.where((s>=threshold)&(s>l),-1,0))

def replay(T,D,S,Y,B,actions,foldids=None):
    active={}; trades=[]; blocks=set(); symbols=set(); per_fold={}
    # Entry order is timestamp then symbol; no future opportunity ranking.
    for k in np.flatnonzero(actions):
        t=T[k]; sym=str(S[k]); active={s:d for s,d in active.items() if d>t}
        if sym in active or len(active)>=MAX_POS: continue
        side=0 if actions[k]==1 else 1; y=float(Y[k,side]); b=float(B[k,side])
        active[sym]=D[k]; trades.append((t,D[k],y,b,sym)); blocks.add(int(t//HORIZON)); symbols.add(sym)
        if foldids is not None:
            f=int(foldids[k]); per_fold[f]=per_fold.get(f,0)+y
    x=np.array([r[2] for r in trades]); b=np.array([r[3] for r in trades]); loss=float(-x[x<0].sum()); gain=float(x[x>0].sum())
    # Drawdown in realized exit order, not entry order.
    ex=sorted(trades,key=lambda r:(r[1],r[0],r[4])); eq=np.r_[0.,np.cumsum([r[2] for r in ex])]
    return dict(trades=len(x),stress=float(x.sum()),base=float(b.sum()),mean=float(x.mean()) if len(x) else None,pf=gain/loss if loss else None,positive_folds=sum(v>0 for v in per_fold.values()),negative_folds=sum(v<0 for v in per_fold.values()),best_removed=float(x.sum()-max(0.,float(x.max()))) if len(x) else 0.,drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),blocks=len(blocks),symbols=len(symbols),win_rate=float((x>0).mean()) if len(x) else None)

def qualifies(r,min_folds=3):
    return (r['trades']>=MIN_TRADES and r['stress']>0 and r['base']>0 and r['best_removed']>0 and (r['pf'] is None or r['pf']>1.1) and r['positive_folds']>=min_folds and r['blocks']>=8 and r['symbols']>=5)

def prove(threshold):
    # Same integer branch semantics as the emitted policy. Verify absence of
    # illegal actions, below-threshold entries, wrong direction and missed entry.
    smt=f'''(set-logic QF_LIA)
(declare-const l Int)
(declare-const s Int)
(define-fun a () Int (ite (and (>= l {threshold}) (>= l s)) 1 (ite (and (>= s {threshold}) (> s l)) (- 1) 0)))
(assert (or (and (distinct a 1) (distinct a (- 1)) (distinct a 0)) (and (= a 1) (or (< l {threshold}) (< l s))) (and (= a (- 1)) (or (< s {threshold}) (<= s l))) (and (= a 0) (or (>= l {threshold}) (>= s {threshold})))))
(check-sat)
'''
    (OUT/'gate.smt2').write_text(smt)
    exe=shutil.which('cvc5')
    if exe:
        p=subprocess.run([exe,'--lang=smt2',str(OUT/'gate.smt2')],capture_output=True,text=True,timeout=15)
        return p.returncode==0 and p.stdout.strip()=='unsat', 'cvc5_cli:'+p.stdout.strip()
    # Probe installed Python environments without installing packages.
    helper='''import cvc5,sys\nfrom cvc5 import Kind\ns=cvc5.Solver(); s.setLogic("QF_LIA")\nl=s.mkConst(s.getIntegerSort(),"l"); r=s.mkConst(s.getIntegerSort(),"r"); t=s.mkInteger(int(sys.argv[1])); z=s.mkInteger(0); p=s.mkInteger(1); n=s.mkInteger(-1)\nf=s.mkTerm\na=f(Kind.ITE,f(Kind.AND,f(Kind.GEQ,l,t),f(Kind.GEQ,l,r)),p,f(Kind.ITE,f(Kind.AND,f(Kind.GEQ,r,t),f(Kind.GT,r,l)),n,z))\ns.assertFormula(f(Kind.OR,f(Kind.AND,f(Kind.DISTINCT,a,p),f(Kind.DISTINCT,a,n),f(Kind.DISTINCT,a,z)),f(Kind.AND,f(Kind.EQUAL,a,p),f(Kind.OR,f(Kind.LT,l,t),f(Kind.LT,l,r))),f(Kind.AND,f(Kind.EQUAL,a,n),f(Kind.OR,f(Kind.LT,r,t),f(Kind.LEQ,r,l))),f(Kind.AND,f(Kind.EQUAL,a,z),f(Kind.OR,f(Kind.GEQ,l,t),f(Kind.GEQ,r,t)))))\nprint(s.checkSat())\n'''
    for py in dict.fromkeys([sys.executable,str(ROOT/'.venv/bin/python'),str(ROOT/'.venv-cvc5/bin/python'),str(SRC/'.venv/bin/python')]):
        if not Path(py).exists(): continue
        p=subprocess.run([py,'-c',helper,str(threshold)],capture_output=True,text=True,timeout=15)
        if p.returncode==0: return p.stdout.strip()=='unsat','cvc5_python:'+p.stdout.strip()
    return False,'CVC5_UNAVAILABLE_OR_API_ERROR'

def emit(folder,m,margin,sources,mode,cols):
    # Fixed source template; numeric model is serialized, no arbitrary code execution.
    spec=dict(model=m,margin=margin,mode=mode,columns=cols,programs=sources)
    src='import numpy as np\nSPEC = '+repr(spec)+'\nTHRESHOLD = '+str(max(1,margin*1000))+'\n'+POLICY+'''\ndef predict(features):\n    m=SPEC['model']; U=np.clip((np.asarray(features,float)-np.array(m['mu']))/np.array(m['sd']),-8,8)\n    if m['nonlinear']: U=np.column_stack((U,U**2,np.abs(U),np.tanh(U)))\n    z=np.column_stack((np.ones(len(U)),U))@np.array(m['w'])\n    if not np.isfinite(z).all(): raise ValueError('NONFINITE_PREDICTION')\n    c=np.maximum(z[:,1],0); v=z[:,0]\n    return np.rint(np.clip(np.column_stack((v-c,-v-c)),-1e6,1e6)*1000).astype(np.int64)\n'''
    path=folder/'policy.py'; path.write_text(src); compile(src,str(path),'exec')
    specmod=importlib.util.spec_from_file_location('generated_policy',path); module=importlib.util.module_from_spec(specmod); specmod.loader.exec_module(module)
    t=module.THRESHOLD
    for l,s in itertools.product([-100000,t-1,t,t+1,100000],repeat=2):
        assert module.decide(l,s)==int(decisions(np.array([[l,s]]),margin)[0])
    return module,digest(path.read_bytes())

def features(X,Z,mode):
    return X if mode=='RAW' else Z if mode=='DSL' else np.column_stack((X,Z))

def research(data,sources):
    T,D,S,X,Y,B,now=data; Z=programs(X,sources)
    # Exact output duplicates on the first training window only.
    first=T.min()+1800; initial=D<first
    if initial.sum()<200: return None
    keep=[]; fingerprints=set()
    for j in range(Z.shape[1]):
        key=digest(np.ascontiguousarray(Z[initial,j]).tobytes())
        if key not in fingerprints:
            fingerprints.add(key); keep.append(j)
    sources=[sources[j] for j in keep]; Z=Z[:,keep]
    log('PROGRAM_DEDUP',unique=len(keep))
    modes=['RAW','DSL','COMBINED']; configs=list(itertools.product(modes,[False,True],[30.,300.],LOOKBACKS))
    foldids=np.full(len(T),-1,int); folds=[]
    for start in np.arange(first,T.max()+1,FOLD):
        te=(T>=start)&(T<start+FOLD)
        if (D<start).sum()>=200 and te.any():
            foldids[te]=len(folds); folds.append((float(start),te))
    if len(folds)<4: return None
    results=[]; seen={}
    for mode,nonlinear,reg,lookback in configs:
        F=features(X,Z,mode); P=np.zeros((len(T),2),np.int64); covered=np.zeros(len(T),bool)
        for start,te in folds:
            tr=D<start
            if lookback: tr &= T>=start-lookback
            if tr.sum()<200: continue
            m=train(F,Y,tr,nonlinear,reg); P[te]=predict(F[te],m); covered|=te
        if not covered.any(): continue
        for margin in MARGINS:
            a=decisions(P,margin); a[~covered]=0
            key=digest(a.tobytes())
            r=replay(T,D,S,Y,B,a,foldids)
            r.update(mode=mode,nonlinear=nonlinear,reg=reg,lookback=lookback,margin=margin,coverage=int(covered.sum()),folds=len(folds),behavior=key,duplicate_of=seen.get(key))
            r['qualified_history']=qualifies(r); seen.setdefault(key,len(results)); results.append(r)
    unique=[r for r in results if r['duplicate_of'] is None]
    # A no-trade baseline never counts as a profitable model.
    ranked=sorted(unique,key=lambda r:(r['qualified_history'],r['trades']>=MIN_TRADES,r['stress'],r['best_removed'],-r['drawdown']),reverse=True)
    stamp=str(time.time_ns()); folder=OUT/'runs'/stamp; folder.mkdir(parents=True)
    dump(folder/'research.json',{'rows':len(T),'folds':len(folds),'results':results,'unique_behaviors':len(unique),'independent_final_test':False})
    log('RESEARCH',rows=len(T),folds=len(folds),candidates=len(results),unique=len(unique),qualified=sum(r['qualified_history'] for r in unique),directory=str(folder))
    eligible=[r for r in ranked if r['qualified_history']]
    if not eligible:
        log('NO_HISTORICALLY_QUALIFIED_MODEL',best_active=next((r for r in ranked if r['trades']),None))
    best=eligible[0] if eligible else next((r for r in ranked if r['trades']),ranked[0]); F=features(X,Z,best['mode']); tr=D<=now
    if best['lookback']: tr &= T>=now-best['lookback']
    if tr.sum()<200: log('INSUFFICIENT_FINAL_TRAIN'); return None
    model=train(F,Y,tr,best['nonlinear'],best['reg']); mod,sha=emit(folder,model,best['margin'],sources,best['mode'],list(range(F.shape[1])))
    np.testing.assert_array_equal(mod.predict(F[:100]),predict(F[:100],model))
    ok,proof=prove(mod.THRESHOLD); shutil.copyfile(OUT/'gate.smt2',folder/'gate.smt2'); log('FORMAL_GATE',passed=ok,detail=proof)
    dump(folder/'code_review.json',{'policy_sha256':sha,'formal_pass':ok,'formal_detail':proof,'history_qualified':bool(eligible),'activated':False})
    if not ok or not eligible: return None
    # Start strictly after generation: no used observations enter forward test.
    start=time.time(); state=dict(folder=str(folder),policy_sha256=sha,start=start,end=start+HOLD,history=best,formal=proof)
    dump(folder/'frozen.json',state); dump(OUT/'pending.json',state); log('FROZEN_SHADOW',start=start,end=start+HOLD,policy=str(folder/'policy.py')); return state

def forward(data,state):
    T,D,S,X,Y,B,now=data; folder=Path(state['folder']); path=folder/'policy.py'
    if digest(path.read_bytes())!=state['policy_sha256']: raise RuntimeError('FROZEN_POLICY_HASH_MISMATCH')
    spec=importlib.util.spec_from_file_location('frozen_policy',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mask=(T>=state['start'])&(T<state['end']); count=int(mask.sum())
    if not count: log('SHADOW_WAITING_FOR_RESOLVED_LABELS',rows=0); return
    Z=programs(X[mask],mod.SPEC['programs']); F=features(X[mask],Z,mod.SPEC['mode'])
    p=mod.predict(F); actions=np.array([mod.decide(int(l),int(s)) for l,s in p]); foldids=np.floor((T[mask]-state['start'])/FOLD).astype(int)
    r=replay(T[mask],D[mask],S[mask],Y[mask],B[mask],actions,foldids)
    # Archive watermark past the evaluation window; not a guarantee of complete feed.
    final=now>=state['end']+900 and T.max()>=state['end']
    report=dict(rows=count,metrics=r,complete=bool(final),qualified=bool(final and qualifies(r)),prospective_frozen_label_replay=True,actual_live_fills=False,real_orders=0)
    dump(folder/'forward.json',report); log('FORWARD',**report)
    if final:
        if report['qualified']: dump(OUT/'paper_qualified.json',state|{'forward':report})
        (OUT/'pending.json').unlink(); log('CYCLE_CLOSED',qualified=report['qualified'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); ap.add_argument('--selftest',action='store_true'); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'runs').mkdir(exist_ok=True)
    if args.selftest:
        assert np.array_equal(decisions(np.array([[0,0],[1,1],[0,2],[-1,-2]]),0),[0,1,-1,0]); log('SELFTEST_PASS',formal=prove(1)); return
    lock=(OUT/'engine.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=[p['program'] for p in json.loads(DIAG.read_text())]
    last=-1
    while True:
        try:
            data=snapshot(); T,D,S,X,Y,B,now=data
            if (OUT/'pending.json').exists(): forward(data,json.loads((OUT/'pending.json').read_text()))
            else:
                bucket=int(T.max()//HORIZON)
                if bucket!=last:
                    last=bucket; log('SNAPSHOT',rows=len(T),markets=len(set(S)),minutes=float(np.ptp(T)/60),time_buckets=len(np.unique(np.floor(T/HORIZON))))
                    result=research(data,sources)
                    if result is None: log('RESEARCH_ONLY',real_orders=0)
            if args.once: return
        except Exception as e:
            log('ERROR',detail=repr(e));
            if args.once: raise
        time.sleep(60)
if __name__=='__main__': main()
