#!/usr/bin/env python3
"""ARGON meta-research controller. Local read-only archive, no order API.
Generated learner modules are restricted to trusted source templates; the
controller, replay and promotion gates are not mutation targets.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, importlib.util, itertools, json, math, sys, time, fcntl, tempfile, types
from pathlib import Path
import numpy as np
ROOT=Path.home()/'ARGON_OPEN_DEVELOPER'
OUT=ROOT/'META_DEVELOPER_V3'
BASE=ROOT/'DETERMINISTIC_V2_1/engine.py'
FOLD=900; HORIZON=300; HOLD=21600; MIN_TRADES=20; BUDGET=24

# All candidate source is produced by this finite grammar. No arbitrary code
# from the market archive, bank or external synthesis tools is executed.
SPACE={'input':('RAW','DSL','COMBINED'),'basis':('linear','quadratic','interaction'),
       'target':('direct','decompose','hurdle'),'learner':('ridge','huber','recent_weighted'),
       'reg':(10.,100.,1000.),'lookback':(0,3600,7200),'margin':(0,5,10)}
KEYS=tuple(SPACE)
ANCHOR=dict(input='RAW',basis='linear',target='decompose',learner='ridge',reg=100.,lookback=0,margin=0)

def js(p,o):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)); tmp.replace(p)
def log(event,**kw): print(json.dumps(dict(event=event,**kw),allow_nan=False),flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def identity(g): return sha(json.dumps(g,sort_keys=True).encode())
def valid(g): return set(g)==set(KEYS) and all(g[k] in SPACE[k] for k in KEYS)

def render(g):
    assert valid(g)
    g={k:g[k] for k in KEYS}
    # Changing architecture changes the actual function bodies, not just coefficients.
    basis={'linear':'return U','quadratic':'return np.column_stack((U,U**2,np.abs(U),np.tanh(U)))',
           'interaction':'return np.column_stack((U,np.abs(U), *[U[:,i]*U[:,j] for i in range(min(U.shape[1],12)) for j in range(i+1,min(U.shape[1],12))]))'}[g['basis']]
    weights={'ridge':'weights=np.ones(len(U))','huber':'weights=np.ones(len(U))',
             'recent_weighted':'weights=np.exp(np.clip((T-T.max())/1800.,-8,0))'}[g['learner']]
    robust='''    for _ in range(5):
        for j in range(Y.shape[1]):
            e=Y[:,j]-U@w[:,j]
            scale=max(1.,1.4826*np.median(np.abs(e-np.median(e))))
            q=weights*np.minimum(1.,1.345*scale/np.maximum(np.abs(e),1e-9))
            w[:,j]=np.linalg.solve(U.T@(U*q[:,None])+penalty,U.T@(q*Y[:,j]))
''' if g['learner']=='huber' else ''
    target={'direct':'w=solve(U,Y,T); return [mu,sd,w]',
            'decompose':'z=np.column_stack(((Y[:,0]-Y[:,1])/2,-(Y[:,0]+Y[:,1])/2)); w=solve(U,z,T); return [mu,sd,w]',
            'hurdle':'''p=solve(U,(Y>0).astype(float),T)
    wp=[]; wn=[]
    for j in range(2):
        k=Y[:,j]>0
        # Conditional magnitude; fallback is training-only, never validation.
        wp.append(solve(U[k],Y[k,j:j+1],T[k])[:,0] if k.sum()>=30 else np.r_[max(0.,Y[k,j].mean()) if k.any() else 0.,np.zeros(U.shape[1]-1)])
        k=~k
        wn.append(solve(U[k],-Y[k,j:j+1],T[k])[:,0] if k.sum()>=30 else np.r_[max(0.,-Y[k,j].mean()) if k.any() else 0.,np.zeros(U.shape[1]-1)])
    return [mu,sd,p,np.column_stack(wp),np.column_stack(wn)]'''}[g['target']]
    pred={'direct':'return U@state[2]', 'decompose':'z=U@state[2]; c=np.maximum(z[:,1],0); return np.column_stack((z[:,0]-c,-z[:,0]-c))',
          'hurdle':'p=np.clip(U@state[2],0,1); return p*np.maximum(U@state[3],0)-(1-p)*np.maximum(U@state[4],0)'}[g['target']]
    return f'''import numpy as np
ARCH={g!r}
def basis(U):
    {basis}
def design(X,mu,sd):
    U=basis(np.clip((X-mu)/sd,-8,8))
    return np.column_stack((np.ones(len(U)),U))
def solve(U,Y,T):
    {weights}
    penalty=np.eye(U.shape[1])*{g['reg']!r}; penalty[0,0]=0
    w=np.linalg.solve(U.T@(U*weights[:,None])+penalty,U.T@(Y*weights[:,None]))
{robust}    return w
def train(X,Y,T):
    mu=X.mean(0); sd=np.maximum(X.std(0),1e-8); U=design(X,mu,sd)
    {target}
def predict(X,state):
    U=design(X,state[0],state[1])
    {pred}
'''

def module(g):
    src=render(g); m=types.ModuleType('candidate_'+identity(g)[:12]); exec(compile(src,'<generated_learner>','exec'),m.__dict__); return m,src

def base_module():
    spec=importlib.util.spec_from_file_location('argon_base',BASE); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def actions(p,margin):
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all(): raise ValueError('BAD_PREDICTIONS')
    v=np.rint(np.clip(p,-1e6,1e6)*1000).astype(np.int64); l,s=v.T; t=max(1,margin*1000)
    return np.where((l>=t)&(l>=s),1,np.where((s>=t)&(s>l),-1,0))

def replay(data,a,fold):
    T,D,S,X,Y,B=data[:6]; active={}; trades=[]
    for i in np.flatnonzero(a):
        t=T[i]; s=str(S[i]); active={k:v for k,v in active.items() if v>t}
        if s in active or len(active)>=3: continue
        j=0 if a[i]==1 else 1; active[s]=D[i]; trades.append((t,D[i],s,float(Y[i,j]),float(B[i,j]),int(fold[i])))
    x=np.array([r[3] for r in trades]); net=float(x.sum()); base=sum(r[4] for r in trades); loss=float(-x[x<0].sum()); gain=float(x[x>0].sum()); f={}
    for r in trades: f[r[5]]=f.get(r[5],0.)+r[3]
    eq=np.r_[0.,np.cumsum([r[3] for r in sorted(trades,key=lambda r:(r[1],r[0],r[2]))])]
    return dict(trades=len(trades),stress=net,base=float(base),pf=gain/loss if loss else None,positive_folds=sum(v>0 for v in f.values()),negative_folds=sum(v<0 for v in f.values()),blocks=len(set(int(r[0]//HORIZON) for r in trades)),symbols=len(set(r[2] for r in trades)),best_removed=net-max(0.,float(x.max())) if len(x) else 0.,drawdown=float(np.max(np.maximum.accumulate(eq)-eq)),fold_net={str(k):v for k,v in f.items()})

def qualifies(r):
    return r['trades']>=MIN_TRADES and r['stress']>0 and r['base']>0 and (r['pf'] is None or r['pf']>1.1) and r['positive_folds']>=3 and r['negative_folds']<=r['positive_folds'] and r['blocks']>=8 and r['symbols']>=5 and r['best_removed']>0 and r['drawdown']<=2*r['stress']
def fitness(r):
    return (r['stress']-200-.25*r['drawdown'])/(r['trades']+20)-5*r['negative_folds']/max(1,r['positive_folds']+r['negative_folds'])
def slice_data(data,k): return tuple(x[k] for x in data[:6])+(data[6],)

def library(base,X,sources,init):
    cols=[]; names=[]; seen=set(); rejected=[]
    for s in sorted(set(sources)):
        try:
            v=base.programs(X,[s])[:,0]; u=v[init]; sd=u.std()
            if sd<1e-12: continue
            z=np.round((u-u.mean())/sd,9); z[z==0]=0; key=min(sha(z.tobytes()),sha((-z+0.).tobytes()))
            if key in seen: continue
            seen.add(key); cols.append(v); names.append(s)
        except Exception as e: rejected.append(dict(program=s,error=repr(e)))
        if len(names)>=16: break
    return (np.column_stack(cols) if cols else np.empty((len(X),0))),names,rejected

def inputs(X,Z,kind):
    if kind=='RAW': return X
    if Z.shape[1]==0: raise ValueError('NO_VALID_DSL')
    return Z if kind=='DSL' else np.column_stack((X,Z))

def train_mask(T,D,start,g): return (D<start)&((T>=start-g['lookback']) if g['lookback'] else True)

def evaluate(data,F,g,folds):
    T,D,S,X,Y,B,now=data; m,src=module(g); a=np.zeros(len(T),int); fi=np.full(len(T),-1,int)
    for f,(start,test) in enumerate(folds):
        k=train_mask(T,D,start,g)
        if k.sum()<200: raise ValueError('INSUFFICIENT_TRAIN')
        assert D[k].max()<T[test].min()
        state=m.train(F[k],Y[k],T[k]); p=m.predict(F[test],state); a[test]=actions(p,g['margin']); fi[test]=f
    r=replay(data,a,fi); return dict(**r,fitness=fitness(r),qualified=qualifies(r),behavior=sha(a.tobytes()),source_sha256=sha(src.encode()))

def bank_load():
    p=OUT/'BANK.json'; return json.loads(p.read_text()) if p.exists() else dict(generation=0,seen={},last_bucket=None,incumbent=ANCHOR,last_cohort=[])

def proposals(bank):
    # New architecture source candidates are deterministic. Each round has global
    # exploration and local changes around the previous cohort, re-scored below.
    import random
    rng=random.Random(20261215+bank['generation']); incumbent=bank['incumbent']; pool=[incumbent,ANCHOR]
    pool += [r['genome'] for r in bank.get('last_cohort',[])[:6] if valid(r['genome'])]
    selected={identity(g):g for g in pool}; fresh={}
    diagnosis=bank.get('diagnosis',{}); focus=diagnosis.get('focus','EXPLORE')
    for i in range(2000):
        if len(fresh)>=BUDGET: break
        if i%3==0: g={k:rng.choice(SPACE[k]) for k in KEYS}
        else:
            g=dict(rng.choice(pool));
            for k in rng.sample(KEYS,1+(i%2)): g[k]=rng.choice(SPACE[k])
            if i%3==1:
                if focus=='NO_EDGE': g['target']=rng.choice(('direct','hurdle')); g['basis']=rng.choice(SPACE['basis'])
                elif focus=='REGIME_INSTABILITY': g['learner']='recent_weighted'; g['lookback']=rng.choice((3600,7200))
                elif focus=='LOW_SUPPORT': g['margin']=0; g['target']=rng.choice(SPACE['target'])
                elif focus=='DUPLICATE_BEHAVIOR': g['basis']=rng.choice(('quadratic','interaction')); g['input']=rng.choice(SPACE['input'])
        key=identity(g)
        if key not in bank['seen'] and key not in selected: fresh[key]=g
    return selected|fresh,len(fresh)

def save_candidate(folder,g):
    m,src=module(g); p=folder/(identity(g)+'.py'); p.write_text(src); return m,p

def diagnostics(results):
    ok=[r for r in results if r['status']=='OK']; active=[r for r in ok if r['trades']]; unique=len(set(r['behavior'] for r in ok)); pos=sum(r['stress']>0 for r in active)
    return dict(duplicate_behaviors=len(ok)-unique,no_trade=len(ok)-len(active),positive=pos,failed=len(results)-len(ok),qualified=sum(r['qualified'] for r in ok),unique=unique)

def fit_frozen(data,F,g,folder,names):
    T,D,S,X,Y,B,now=data; m,p=save_candidate(folder,g); k=train_mask(T,D,now,g)
    if k.sum()<200: raise ValueError('INSUFFICIENT_FINAL_TRAIN')
    state=m.train(F[k],Y[k],T[k]); test=F[k][:50]; p1=m.predict(test,state); p2=m.predict(test,[np.asarray(v) for v in [x.tolist() for x in state]])
    np.testing.assert_array_equal(actions(p1,g['margin']),actions(p2,g['margin']))
    return dict(genome=g,source=p.name,sha256=sha(p.read_bytes()),state=[v.tolist() for v in state],programs=names if g['input']!='RAW' else [])

def research(base,data,bank):
    # Fixed history window cap; don't split chronological groups on fold edges.
    T,D,S,X,Y,B,now=data
    if len(T)>80000: data=slice_data(data,np.arange(len(T))>=len(T)-80000); T,D,S,X,Y,B,now=data
    start=T.min()+1800; folds=[]
    for t in np.arange(start,T.max()-FOLD+1,FOLD):
        k=(T>=t)&(T<t+FOLD)
        if k.any() and (D<t).sum()>=200: folds.append((float(t),k))
    if len(folds)<4: log('INSUFFICIENT_HISTORY',folds=len(folds)); return
    sources=[p['program'] for p in json.loads(base.DIAG.read_text())]
    Z,names,bad=library(base,X,sources,D<start)
    folder=OUT/'runs'/str(time.time_ns()); folder.mkdir(parents=True)
    genomes,new=proposals(bank); results=[]; seen=set()
    for key,g in sorted(genomes.items()):
        try:
            _,p=save_candidate(folder,g); r=evaluate(data,inputs(X,Z,g['input']),g,folds); r.update(status='OK',genome=g,id=key,duplicate=r['behavior'] in seen); seen.add(r['behavior'])
        except Exception as e: r=dict(status='ERROR',genome=g,id=key,error=repr(e))
        results.append(r); bank['seen'][key]=dict(generation=bank['generation']+1,status=r['status'],fitness=r.get('fitness'),stress=r.get('stress'),error=r.get('error'))
    ok=[r for r in results if r['status']=='OK']; ranked=sorted(ok,key=lambda r:(r['qualified'],r['fitness'],r['stress'],r['id']),reverse=True)
    # Keep a behavior-diverse cohort, re-evaluate next generation on same data.
    cohort=[]; seen=set()
    for r in ranked:
        if r['behavior'] in seen: continue
        seen.add(r['behavior']); cohort.append(r)
    incumbent=next((r for r in ok if r['id']==identity(bank['incumbent'])),None)
    anchor=next((r for r in ok if r['id']==identity(ANCHOR)),None)
    bank['generation']+=1; bank['last_bucket']=int(T.max()//HORIZON); bank['last_cohort']=cohort[:6]
    diag=diagnostics(results)
    active=[r for r in ok if r['trades']>0]
    if diag['no_trade']>=max(1,len(ok)//2): focus='NO_EDGE'
    elif diag['duplicate_behaviors']>=max(1,len(ok)//2): focus='DUPLICATE_BEHAVIOR'
    elif active and max(r['trades'] for r in active)<MIN_TRADES: focus='LOW_SUPPORT'
    elif active and sum(r['negative_folds']>r['positive_folds'] for r in active)>=len(active)/2: focus='REGIME_INSTABILITY'
    else: focus='EXPLORE'
    bank['diagnosis']=dict(focus=focus,**diag)
    log('DIAGNOSIS',focus=focus,**diag)
    report=dict(generation=bank['generation'],new_sources=new,folds=len(folds),rows=len(T),dsl_programs=names,dsl_errors=bad,diagnostics=diag,results=results,independent_final_test=False)
    js(folder/'RESEARCH.json',report); js(OUT/'BANK.json',bank)
    log('META_GENERATION',generation=bank['generation'],new_sources=new,bank=len(bank['seen']),folds=len(folds),dsl=len(names),**diag,folder=str(folder))
    if cohort: log('BEST_RESEARCH',genome=cohort[0]['genome'],stress=cohort[0]['stress'],trades=cohort[0]['trades'],fitness=cohort[0]['fitness'],qualified=cohort[0]['qualified'])
    if incumbent is None or anchor is None: log('RESEARCH_ONLY',reason='BENCHMARK_ERROR'); return
    candidates=[r for r in cohort if r['id']!=incumbent['id'] and r['qualified'] and r['stress']>max(0.,incumbent['stress'],anchor['stress']) and r['fitness']>incumbent['fitness']]
    if not candidates: log('RESEARCH_ONLY',reason='NO_ROBUST_IMPROVEMENT',real_orders=0); return
    g=candidates[0]['genome']; formal,detail=base.prove(max(1,g['margin']*1000)); log('FORMAL_GATE',passed=formal,detail=detail)
    if not formal: return
    specs={}
    for tag,h in [('challenger',g),('incumbent',bank['incumbent']),('anchor',ANCHOR)]: specs[tag]=fit_frozen(data,inputs(X,Z,h['input']),h,folder,names)
    # Freeze fitted state and hash before any evaluation entries exist.
    begin=max(time.time(),now); state=dict(folder=str(folder),start=begin,end=begin+HOLD,models=specs,formal=detail,history=candidates[0],controller_sha256=sha(Path(__file__).read_bytes()),base_sha256=sha(BASE.read_bytes()))
    js(folder/'FROZEN.json',state); js(OUT/'PENDING.json',state); log('FROZEN_CHALLENGE',start=begin,end=begin+HOLD,real_orders=0)

def forward(base,data,bank,state):
    T,D,S,X,Y,B,now=data; folder=Path(state['folder'])
    if json.loads((folder/'FROZEN.json').read_text())!=state: raise RuntimeError('FROZEN_STATE_MISMATCH')
    k=(T>=state['start'])&(T<state['end'])
    if state['controller_sha256']!=sha(Path(__file__).read_bytes()) or state['base_sha256']!=sha(BASE.read_bytes()): raise RuntimeError('VALIDATOR_CHANGED_DURING_HOLDOUT')
    # Only rows actually resolved; past window is never re-used as a promotion test.
    complete=now>=state['end']+900 and T.max()>=state['end']; reports={}
    if k.any():
        d=slice_data(data,k); fi=np.floor((T[k]-state['start'])/FOLD).astype(int)
        for tag,s in state['models'].items():
            g=s['genome']; m,src=module(g); p=folder/s['source']
            if sha(p.read_bytes())!=s['sha256'] or sha(src.encode())!=s['sha256']: raise RuntimeError('SOURCE_HASH_MISMATCH')
            Z=base.programs(X[k],s['programs']); F=inputs(X[k],Z,g['input']); a=actions(m.predict(F,[np.asarray(v) for v in s['state']]),g['margin']); reports[tag]=replay(d,a,fi)
    # Require broad time coverage; no claims of independent coin observations.
    coverage=len(np.unique(np.floor((T[k]-state['start'])/HORIZON))); coverage_ok=coverage>=int(.8*HOLD/HORIZON)
    c=reports.get('challenger'); b=reports.get('incumbent'); a=reports.get('anchor')
    accepted=bool(complete and coverage_ok and c and b and a and qualifies(c) and c['stress']>max(0.,b['stress'],a['stress']) and fitness(c)>fitness(b))
    r=dict(rows=int(k.sum()),time_buckets=coverage,complete=bool(complete),accepted=accepted,metrics=reports,actual_live_fills=False,real_orders=0)
    js(folder/'FORWARD.json',r); log('FORWARD',**r)
    if complete:
        if accepted:
            bank['incumbent']=state['models']['challenger']['genome']; js(OUT/'BANK.json',bank); js(OUT/'RESEARCH_CHAMPION.json',dict(frozen=state,forward=r))
        (OUT/'PENDING.json').unlink(); log('PROMOTED_RESEARCH_ARCHITECTURE' if accepted else 'ROLLBACK_KEEP_INCUMBENT',real_orders=0)

def selftest():
    rng=np.random.default_rng(19); n=1600; T=np.arange(n)*10.; D=T+300; S=np.array(['S'+str(i%10) for i in range(n)]); X=rng.normal(size=(n,4)); movement=90*X[:,0]; Y=np.column_stack((movement-15,-movement-15)); B=Y+8; data=(T,D,S,X,Y,B,float(D.max()+1)); folds=[(s,(T>=s)&(T<s+900)) for s in (3600,4500,5400,6300,7200,8100)]
    checked=0
    for basis,target,learner in itertools.product(SPACE['basis'],SPACE['target'],SPACE['learner']):
        g=ANCHOR|dict(basis=basis,target=target,learner=learner); m,src=module(g); r=evaluate(data,X,g,folds); assert np.isfinite(r['stress']); checked+=1
    assert np.array_equal(actions(np.array([[0,0],[1,1],[-1,2]]),0),[0,1,-1]); assert not qualifies(dict(trades=2,stress=100,base=110,pf=None,positive_folds=1,negative_folds=0,blocks=1,symbols=2,best_removed=20,drawdown=0))
    b=dict(generation=0,seen={},incumbent=ANCHOR,last_cohort=[]); q,new=proposals(b); assert new==BUDGET; b['seen']={k:{} for k in q}; b['generation']=1; q2,new2=proposals(b); assert new2==BUDGET and len(set(q2)-set(q))==BUDGET
    log('SELFTEST',generated_architectures=checked,deterministic_proposals=True,qualification_gate=True,synthetic_only=True)

def main():
    global OUT
    ap=argparse.ArgumentParser(); ap.add_argument('--selftest',action='store_true'); ap.add_argument('--once',action='store_true'); args=ap.parse_args()
    if args.selftest: selftest(); return
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'runs').mkdir(exist_ok=True); lock=(OUT/'engine.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base=base_module(); base.OUT=OUT; ok,detail=base.prove(1); log('CVC5_SELFTEST',passed=ok,detail=detail)
    if not ok: raise SystemExit(2)
    while True:
        try:
            bank=bank_load(); data=base.snapshot(); T,D,S,X,Y,B,now=data; bucket=int(T.max()//HORIZON)
            if (OUT/'PENDING.json').exists(): forward(base,data,bank,json.loads((OUT/'PENDING.json').read_text()))
            elif bucket!=bank['last_bucket']: research(base,data,bank)
            if args.once: return
        except Exception as e:
            log('ERROR',detail=repr(e));
            if args.once: raise
        time.sleep(30)
if __name__=='__main__': main()
