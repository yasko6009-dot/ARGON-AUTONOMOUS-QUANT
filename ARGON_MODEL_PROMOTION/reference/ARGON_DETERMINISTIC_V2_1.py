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

def train(F,Y,mask,nonlinear,reg,learner="ridge"):
    A=F[mask]; mu=A.mean(0); sd=np.maximum(A.std(0),1e-8)
    # Fit directional component and joint friction independently.
    U=design(A,mu,sd,nonlinear); y=Y[mask]
    target=np.column_stack(((y[:,0]-y[:,1])/2,-(y[:,0]+y[:,1])/2))
    penalty=np.eye(U.shape[1])*reg; penalty[0,0]=0
    w=np.linalg.solve(U.T@U+penalty,U.T@target)
    if learner == 'huber':
        # Fixed, deterministic IRLS; independent target weights, training only.
        for side in range(2):
            v=w[:,side].copy(); yy=target[:,side]
            for _ in range(5):
                e=yy-U@v
                scale=max(1.,1.4826*np.median(np.abs(e-np.median(e))))
                wt=np.minimum(1.,1.345*scale/np.maximum(np.abs(e),1e-12))
                v=np.linalg.solve(U.T@(U*wt[:,None])+penalty,U.T@(wt*yy))
            w[:,side]=v
    elif learner != 'ridge': raise ValueError('UNKNOWN_LEARNER')
    return dict(mu=mu.tolist(),sd=sd.tolist(),w=w.tolist(),nonlinear=nonlinear,learner=learner)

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
    active={}; trades=[]; blocks=set(); symbols=set(); per_fold={}; fold_counts={}
    # Entry order is timestamp then symbol; no future opportunity ranking.
    for k in np.flatnonzero(actions):
        t=T[k]; sym=str(S[k]); active={s:d for s,d in active.items() if d>t}
        if sym in active or len(active)>=MAX_POS: continue
        side=0 if actions[k]==1 else 1; y=float(Y[k,side]); b=float(B[k,side])
        active[sym]=D[k]; trades.append((t,D[k],y,b,sym)); blocks.add(int(t//HORIZON)); symbols.add(sym)
        if foldids is not None:
            f=int(foldids[k]); per_fold[f]=per_fold.get(f,0)+y; fold_counts[f]=fold_counts.get(f,0)+1
    x=np.array([r[2] for r in trades]); b=np.array([r[3] for r in trades]); loss=float(-x[x<0].sum()); gain=float(x[x>0].sum())
    # Drawdown in realized exit order, not entry order.
    ex=sorted(trades,key=lambda r:(r[1],r[0],r[4])); eq=np.r_[0.,np.cumsum([r[2] for r in ex])]
    return dict(fold_net={str(k):v for k,v in per_fold.items()},fold_trade_counts={str(k):v for k,v in fold_counts.items()},trades=len(x),stress=float(x.sum()),base=float(b.sum()),mean=float(x.mean()) if len(x) else None,pf=gain/loss if loss else None,positive_folds=sum(v>0 for v in per_fold.values()),negative_folds=sum(v<0 for v in per_fold.values()),best_removed=float(x.sum()-max(0.,float(x.max()))) if len(x) else 0.,drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),blocks=len(blocks),symbols=len(symbols),win_rate=float((x>0).mean()) if len(x) else None)

def qualifies(r,min_folds=3):
    return (r['trades']>=MIN_TRADES and r['stress']>0 and r['base']>0 and r['best_removed']>0 and (r['pf'] is None or r['pf']>1.1) and r['positive_folds']>=min_folds and r['blocks']>=8 and r['symbols']>=5)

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

# V2: persistent deterministic genome search, with independent forward gate.
import random
OUT=ROOT/'DETERMINISTIC_V2_1'
NEW_PER_ROUND=48
RECHECK=12
MAX_DSL=12
MIN_FOLDS=4
MAX_HISTORY_ROWS=120000

def genome_id(g):
    return digest(json.dumps(g,sort_keys=True,separators=(',',':')).encode())

def genome(mode='RAW',nonlinear=False,reg=100.,lookback=0,margin=0,programs=(),learner='ridge'):
    g=dict(mode=mode,nonlinear=bool(nonlinear),reg=float(reg),lookback=int(lookback),margin=int(margin),programs=sorted(set(programs)) if mode!='RAW' else [])
    if learner!='ridge': g['learner']=learner
    return g

def body(s):
    if not (s.startswith('(lambda ') and s.endswith(')')): raise ValueError('UNSUPPORTED_DSL')
    return s[8:-1]

def mutation(parent, library, rng):
    g=dict(parent); g['programs']=list(g['programs'])
    op=rng.randrange(8)
    if op==0: g['mode']=rng.choice(['RAW','DSL','COMBINED'])
    elif op==1: g['nonlinear']=not g['nonlinear']
    elif op==2: g['reg']=rng.choice([3.,10.,30.,100.,300.,1000.])
    elif op==3: g['lookback']=rng.choice([0,1800,3600,7200,14400])
    elif op==4: g['margin']=rng.choice([0,2,5,10,15,20])
    elif op==7: g['learner']='huber' if g.get('learner','ridge')=='ridge' else 'ridge'
    else:
        if g['mode']=='RAW': g['mode']='COMBINED'
        a,b=rng.choices(sorted(set(library+g['programs'])),k=2)
        if op==5:
            new=a
        else:
            kind=rng.choice(['madd','msub','mavg','mneg'])
            new='(lambda ('+kind+' '+body(a)+((' '+body(b)) if kind!='mneg' else '')+'))'
        if len(new)>512: new=a
        if len(g['programs'])>=MAX_DSL or (g['programs'] and rng.random()<.5):
            g['programs'][rng.randrange(len(g['programs']))]=new
        else: g['programs'].append(new)
    if g['mode']!='RAW' and not g['programs']: g['programs']=[rng.choice(library)]
    return genome(**g)

def bank_load():
    p=OUT/'EVOLUTION_BANK.json'
    return json.loads(p.read_text()) if p.exists() else {'generation':0,'genomes':{},'last_snapshot':None}

def score_key(r):
    # Selection heuristic, not a confidence interval or profit guarantee.
    n=r.get('trades',0); pos=r.get('positive_folds',0); neg=r.get('negative_folds',0)
    stress=r.get('stress',0.); dd=r.get('drawdown',0.)
    if not n: return (False,False,-1e12,0.,r.get('id',''))
    support=(stress-20*10)/(n+20)
    fitness=support-0.25*dd/(n+20)-5*neg/max(1,pos+neg)
    return (bool(r.get('qualified_history')),True,fitness,stress,r.get('id',''))

def seeds(bank,library):
    # Only use the most recent evaluated cohort, never compare stale snapshots.
    anchors=[genome('RAW',False,100,0,0),genome('RAW',True,100,0,0),
             genome('COMBINED',False,100,0,0,library[:MAX_DSL]),genome('DSL',False,100,0,0,library[:MAX_DSL]),
             genome('RAW',False,100,0,0,learner='huber'),genome('COMBINED',False,100,0,0,library[:MAX_DSL],learner='huber')]
    old=sorted((x for x in bank['genomes'].values() if x.get('last',{}).get('status')=='OK' and not x['last'].get('duplicate_of') and x.get('history') and x['history'][-1].get('snapshot')==bank['last_snapshot']),key=lambda x:score_key(x['last']),reverse=True)
    return {genome_id(g):g for g in anchors+[x['genome'] for x in old[:RECHECK]]}

def children(bank,library,results,seed_genomes):
    rng=random.Random(20261215+bank['generation']); known=bank['genomes']; new={}
    ranked=sorted((r for r in results if r['status']=='OK' and r.get('duplicate_of') is None and r.get('trades',0)>0),key=score_key,reverse=True)
    # All parent fitness values above are from the CURRENT snapshot.
    pool=[r['genome'] for r in ranked[:RECHECK]] or list(seed_genomes.values())
    # Reserve exploration from anchors; do not let a single lineage dominate.
    anchors=list(seed_genomes.values())[:6]
    for _ in range(NEW_PER_ROUND*100):
        if len(new)>=NEW_PER_ROUND: break
        g=mutation(rng.choice(anchors if len(new)%3==0 else pool),library,rng); key=genome_id(g)
        if key in known or key in seed_genomes or key in new: continue
        new[key]=g
    return new

def prove(threshold):
    # Counterexample search. The SMT formula checks the emitted integer rule,
    # not the economic predictions or the complete Python execution engine.
    assert isinstance(threshold,int) and threshold>=1
    smt=f'''(set-logic QF_LIA)
(declare-const l Int)
(declare-const s Int)
(define-fun a () Int (ite (and (>= l {threshold}) (>= l s)) 1 (ite (and (>= s {threshold}) (> s l)) (- 1) 0)))
(assert (or (and (distinct a 1) (distinct a (- 1)) (distinct a 0)) (and (= a 1) (or (< l {threshold}) (< l s))) (and (= a (- 1)) (or (< s {threshold}) (<= s l))) (and (= a 0) (or (>= l {threshold}) (>= s {threshold})))))
(check-sat)
'''
    path=OUT/'gate.smt2'; path.write_text(smt)
    helper='''import cvc5,sys
from cvc5 import Kind
if hasattr(cvc5,"TermManager"):
    tm=cvc5.TermManager(); s=cvc5.Solver(tm)
else:
    s=cvc5.Solver(); tm=s
s.setLogic("QF_LIA")
l=tm.mkConst(tm.getIntegerSort(),"l"); r=tm.mkConst(tm.getIntegerSort(),"r"); t=tm.mkInteger(int(sys.argv[1])); z=tm.mkInteger(0); p=tm.mkInteger(1); n=tm.mkInteger(-1)
f=tm.mkTerm
a=f(Kind.ITE,f(Kind.AND,f(Kind.GEQ,l,t),f(Kind.GEQ,l,r)),p,f(Kind.ITE,f(Kind.AND,f(Kind.GEQ,r,t),f(Kind.GT,r,l)),n,z))
s.assertFormula(f(Kind.OR,f(Kind.AND,f(Kind.DISTINCT,a,p),f(Kind.DISTINCT,a,n),f(Kind.DISTINCT,a,z)),f(Kind.AND,f(Kind.EQUAL,a,p),f(Kind.OR,f(Kind.LT,l,t),f(Kind.LT,l,r))),f(Kind.AND,f(Kind.EQUAL,a,n),f(Kind.OR,f(Kind.LT,r,t),f(Kind.LEQ,r,l))),f(Kind.AND,f(Kind.EQUAL,a,z),f(Kind.OR,f(Kind.GEQ,l,t),f(Kind.GEQ,r,t)))))
print(s.checkSat())
'''
    errors=[]; cmds=[]
    exe=os.environ.get('ARGON_CVC5_BIN') or shutil.which('cvc5')
    if exe: cmds.append([exe,'--lang=smt2',str(path)])
    py=[os.environ.get('ARGON_CVC5_PY'),str(ROOT/'.venv-cvc5-v2/bin/python'),sys.executable,str(ROOT/'.venv/bin/python'),str(ROOT/'.venv-cvc5/bin/python')]
    for pattern in ['*/.venv/bin/python','*/.venv-cvc5/bin/python','ARGON_OPEN_DEVELOPER/*/.venv/bin/python']:
        py.extend(str(x) for x in sorted(HOME.glob(pattern)))
    for x in dict.fromkeys(py):
        if x and Path(x).is_file(): cmds.append([x,'-c',helper,str(threshold)])
    for cmd in cmds:
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=10)
            if p.returncode==0 and p.stdout.strip()=='unsat':
                dump(OUT/'CVC5_DIAGNOSTICS.json',{'passed':True,'solver':cmd[0],'prior_errors':errors})
                return True,'cvc5:'+cmd[0]+':unsat'
            errors.append({'solver':cmd[0],'returncode':p.returncode,'stdout':p.stdout[-500:],'stderr':p.stderr[-1000:]})
            # A genuine counterexample must never be hidden by another backend.
            if p.returncode==0 and p.stdout.strip()=='sat': break
        except (OSError,subprocess.TimeoutExpired) as e: errors.append({'solver':cmd[0],'error':repr(e)})
    dump(OUT/'CVC5_DIAGNOSTICS.json',{'passed':False,'errors':errors})
    return False,'CVC5_FAILED: see CVC5_DIAGNOSTICS.json'

def research(data,sources):
    T,D,S,X,Y,B,now=data
    # Keep full archive for forward tests, cap research memory only.
    if len(T)>MAX_HISTORY_ROWS:
        T,D,S,X,Y,B=[a[-MAX_HISTORY_ROWS:] for a in (T,D,S,X,Y,B)]
    first=T.min()+1800; init=D<first
    folds=[]; foldids=np.full(len(T),-1,int)
    for start in np.arange(first,T.max()-FOLD+1,FOLD):
        te=(T>=start)&(T<start+FOLD)
        if (D<start).sum()>=200 and te.any():
            foldids[te]=len(folds); folds.append((float(start),te))
    if len(folds)<MIN_FOLDS: log('INSUFFICIENT_COMPLETE_FOLDS',folds=len(folds)); return None
    bank=bank_load(); snap=digest(T.tobytes()+D.tobytes()+Y.tobytes()+B.tobytes()+X.tobytes()+S.tobytes())
    if bank.get('schema')=='2.1' and bank['last_snapshot']==snap: log('SNAPSHOT_ALREADY_RESEARCHED'); return None
    cache={}; bad={}; library=[]; fingerprints=set()
    def col(source):
        if source in bad: raise ValueError(bad[source])
        if source not in cache:
            try: cache[source]=programs(X,[source])[:,0]
            except Exception as e: bad[source]=repr(e); raise
        return cache[source]
    for source in sources:
        try:
            body(source); z=col(source); u=z[init]; sd=u.std()
            if sd<1e-12: continue
            z0=np.round((u-u.mean())/sd,10)
            key=min(digest(z0.tobytes()),digest((-z0+0.).tobytes()))
            if key not in fingerprints: library.append(source); fingerprints.add(key)
        except Exception as e: bad[source]=repr(e)
    if not library: log('NO_VALID_DSL_PROGRAMS',errors=bad); return None
    log('PROGRAM_DEDUP',unique=len(library),invalid=len(bad))
    seed_genomes=seeds(bank,library); results=[]; seen={}
    def get_features(g):
        src=g['programs']; z=np.column_stack([col(p) for p in src]) if src else np.empty((len(X),0))
        return features(X,z,g['mode'])
    def evaluate(key,g):
        try:
            F=get_features(g); P=np.zeros((len(T),2),np.int64); covered=np.zeros(len(T),bool)
            for start,te in folds:
                tr=D<start
                if g['lookback']: tr &= T>=start-g['lookback']
                if tr.sum()<200: break
                m=train(F,Y,tr,g['nonlinear'],g['reg'],g.get('learner','ridge')); P[te]=predict(F[te],m); covered|=te
            if not np.array_equal(covered,foldids>=0): raise ValueError('INCOMPLETE_FOLD_COVERAGE')
            a=decisions(P,g['margin']); a[~covered]=0
            bh=digest(a.tobytes()); r=replay(T,D,S,Y,B,a,foldids)
            r.update(id=key,status='OK',genome=g,behavior=bh,duplicate_of=seen.get(bh),coverage=int(covered.sum()),folds=len(folds))
            r['qualified_history']=bool(qualifies(r) and r['negative_folds']<=r['positive_folds'] and r['drawdown']<=r['stress']*2)
            r['selection_fitness']=score_key(r)[2]
            seen.setdefault(bh,key)
        except Exception as e: r=dict(id=key,status='REJECTED',genome=g,error=repr(e))
        results.append(r)
        record=bank['genomes'].setdefault(key,{'genome':g,'first_generation':bank['generation'],'history':[]})
        record['last']=r; record['history'].append({'generation':bank['generation'],'snapshot':snap,'status':r['status'],'stress':r.get('stress'),'trades':r.get('trades'),'error':r.get('error')})
    for key,g in seed_genomes.items(): evaluate(key,g)
    fresh=children(bank,library,results,seed_genomes); new=len(fresh)
    for key,g in fresh.items(): evaluate(key,g)
    bank['schema']='2.1'; bank['last_snapshot']=snap; bank['generation']+=1; dump(OUT/'EVOLUTION_BANK.json',bank)
    folder=OUT/'runs'/str(time.time_ns()); folder.mkdir(parents=True)
    ranked=sorted([r for r in results if r['status']=='OK' and r['duplicate_of'] is None],key=score_key,reverse=True)
    eligible=[r for r in ranked if r['qualified_history']]
    dump(folder/'research.json',dict(generation=bank['generation'],snapshot=snap,rows=len(T),folds=len(folds),new_genomes=new,results=results,independent_final_test=False,dsl_errors=bad))
    log('EVOLUTION',generation=bank['generation'],new_genomes=new,bank_size=len(bank['genomes']),evaluated=len(results),unique=len(ranked),qualified=len(eligible),active=sum(r['trades']>0 for r in ranked),positive=sum(r['stress']>0 for r in ranked),folder=str(folder))
    best=eligible[0] if eligible else next((r for r in ranked if r['trades']),None)
    if best: log('SELECTION',id=best['id'],fitness=best['selection_fitness'],learner=best['genome'].get('learner','ridge'),fold_net=best['fold_net'])
    if best is None: log('NO_ACTIVE_CANDIDATE'); return None
    g=best['genome']; F=get_features(g); tr=D<=now
    if g['lookback']: tr &= T>=now-g['lookback']
    if tr.sum()<200: log('INSUFFICIENT_FINAL_TRAIN'); return None
    model=train(F,Y,tr,g['nonlinear'],g['reg'],g.get('learner','ridge')); mod,sha=emit(folder,model,g['margin'],g['programs'],g['mode'],list(range(F.shape[1])))
    np.testing.assert_array_equal(mod.predict(F[:100]),predict(F[:100],model))
    ok,proof=prove(mod.THRESHOLD); shutil.copyfile(OUT/'gate.smt2',folder/'gate.smt2')
    dump(folder/'code_review.json',dict(policy_sha256=sha,formal_pass=ok,formal_detail=proof,history_qualified=bool(eligible),genome=g,activated=False))
    log('CANDIDATE_CODE',file=str(folder/'policy.py'),trades=best['trades'],stress=best['stress'],pf=best['pf'],formal=ok,detail=proof,history_qualified=bool(eligible))
    if not ok or not eligible: return None
    start=time.time(); state=dict(folder=str(folder),policy_sha256=sha,start=start,end=start+HOLD,history=best,formal=proof)
    dump(folder/'frozen.json',state); dump(OUT/'pending.json',state); log('FROZEN_SHADOW',start=start,end=start+HOLD,policy=str(folder/'policy.py')); return state


def forward(data,state):
    T,D,S,X,Y,B,now=data; folder=Path(state['folder']); path=folder/'policy.py'
    if digest(path.read_bytes())!=state['policy_sha256']: raise RuntimeError('FROZEN_POLICY_HASH_MISMATCH')
    spec=importlib.util.spec_from_file_location('frozen_policy',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mask=(T>=state['start'])&(T<state['end']); count=int(mask.sum())
    if not count:
        log('SHADOW_WAITING_FOR_RESOLVED_LABELS',rows=0)
        if now>=state['end']+900 and T.max()>=state['end']:
            dump(folder/'forward.json',dict(rows=0,complete=True,qualified=False,reason='NO_FORWARD_DATA',real_orders=0)); (OUT/'pending.json').unlink()
        return
    Z=programs(X[mask],mod.SPEC['programs']); F=features(X[mask],Z,mod.SPEC['mode'])
    p=mod.predict(F); actions=np.array([mod.decide(int(l),int(s)) for l,s in p]); foldids=np.floor((T[mask]-state['start'])/FOLD).astype(int)
    r=replay(T[mask],D[mask],S[mask],Y[mask],B[mask],actions,foldids)
    # Archive watermark past the evaluation window; not a guarantee of complete feed.
    final=now>=state['end']+900 and T.max()>=state['end']
    report=dict(rows=count,metrics=r,complete=bool(final),qualified=bool(final and qualifies(r) and r['negative_folds']<=r['positive_folds'] and r['drawdown']<=r['stress']*2),prospective_frozen_label_replay=True,actual_live_fills=False,real_orders=0)
    dump(folder/'forward.json',report); log('FORWARD',**report)
    if final:
        if report['qualified']: dump(OUT/'paper_qualified.json',state|{'forward':report})
        (OUT/'pending.json').unlink(); log('CYCLE_CLOSED',qualified=report['qualified'])

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--once',action='store_true'); ap.add_argument('--selftest',action='store_true'); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'runs').mkdir(exist_ok=True)
    if args.selftest:
        assert np.array_equal(decisions(np.array([[0,0],[1,1],[0,2],[-1,-2]]),0),[0,1,-1,0]); ok,detail=prove(1); log('SELFTEST',decision_rules=True,formal=ok,detail=detail); raise SystemExit(0 if ok else 2)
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
                    log('SNAPSHOT',rows=len(T),markets=len(set(S)),minutes=float(np.ptp(T)/60),time_buckets=len(np.unique(np.floor(T/HORIZON))))
                    result=research(data,sources)
                    last=bucket
                    if result is None: log('RESEARCH_ONLY',real_orders=0)
            if args.once: return
        except Exception as e:
            log('ERROR',detail=repr(e));
            if args.once: raise
        time.sleep(60)
if __name__=='__main__': main()
