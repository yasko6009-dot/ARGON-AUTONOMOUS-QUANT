#!/usr/bin/env python3
"""Independent prospective model qualification; original engines are read-only.
No generated candidate Python is executed. Real execution is opt-in and uses
an exact-hash-pinned V5 copy with only the numerical model interface adapted.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse, ast, asyncio, fcntl, hashlib, importlib.util, json, math, sqlite3, sys, tempfile, time, threading, types, traceback, subprocess
from pathlib import Path
from decimal import Decimal as D
import numpy as np

HOME=Path.home(); ROOT=HOME/'ARGON_OPEN_DEVELOPER'; QUANT=HOME/'ARGON_AUTONOMOUS_QUANT'; LIVE=HOME/'ARGON_LIVE_MICRO'
DIR=Path(__file__).resolve().parent; REF=DIR/'reference'; STORE=ROOT/'MODEL_PROMOTION_V1'; DB=ROOT/'META_QUANT_DEVELOPER/live_archive.sqlite3'
V5_HASH='6849208a8e957f9825bacbdcc1c3c25c373fdb8c221eb6076061356b7ab3ea2a'
CONT_HASH='1a3edb949497e98cd4c1cbf4d0e294375395c228630df91103517bd5a540f0f2'
BASELINE_HASH='10072e220050b63b786e1c1418a8d3b3a9868158f3d437a51068df03fb41b652'
WINDOW=21600; HOLD=300; FINAL_GRACE=900; FOLD=900; TTL=21600; EXTRA_BPS=5.; MAX_ROWS=250000
MIN_TRADES=20; MIN_THRESHOLD=10000; MIN_COVERAGE=.8; MIN_PF=1.2
LOSS_LIMIT=D('0.05'); MAX_CONSEC_LOSSES=3

def log(event,**kw): print(json.dumps(dict(event=event,ts=time.time(),**kw),default=str,allow_nan=False),flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):
    p=Path(p)
    if p.stat().st_size>32_000_000: raise ValueError('FILE_TOO_LARGE')
    return json.loads(p.read_text())
def write(p,x):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False,mode='wb') as f:
        temp=Path(f.name)
        try:
            f.write(canonical(x)); f.flush(); os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True); raise
    os.replace(temp,p)
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
def imported(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m

def load_references():
    # Reference files bundled unchanged. Candidate source itself is never executed.
    global META
    META=imported(REF/'ARGON_META_DEVELOPER_V3.py','promotion_meta_reference')

DET_RULE='''def decide(long_edge, short_edge):
    if long_edge >= THRESHOLD and long_edge >= short_edge:
        return 1
    if short_edge >= THRESHOLD and short_edge > long_edge:
        return -1
    return 0
'''
DET_PRED='''def predict(features):
    m=SPEC['model']; U=np.clip((np.asarray(features,float)-np.array(m['mu']))/np.array(m['sd']),-8,8)
    if m['nonlinear']: U=np.column_stack((U,U**2,np.abs(U),np.tanh(U)))
    z=np.column_stack((np.ones(len(U)),U))@np.array(m['w'])
    if not np.isfinite(z).all(): raise ValueError('NONFINITE_PREDICTION')
    c=np.maximum(z[:,1],0); v=z[:,0]
    return np.rint(np.clip(np.column_stack((v-c,-v-c)),-1e6,1e6)*1000).astype(np.int64)
'''
def det_source(spec,threshold): return 'import numpy as np\nSPEC = '+repr(spec)+'\nTHRESHOLD = '+str(threshold)+'\n'+DET_RULE+'\n'+DET_PRED

def contained(path,parent):
    p=Path(path).resolve(); parent=Path(parent).resolve()
    if not p.is_relative_to(parent) or p==parent: raise ValueError('OUTSIDE_SOURCE_DIRECTORY')
    return p

def proof_ok(s): return isinstance(s,str) and s.startswith('cvc5:') and s.endswith(':unsat')

def det_model(folder,state):
    src=(folder/'policy.py').read_bytes()
    if len(src)>1_000_000 or sha(src)!=state['policy_sha256']: raise ValueError('DET_HASH_MISMATCH')
    tree=ast.parse(src); fields={}
    for n in tree.body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SPEC','THRESHOLD'):
            fields[n.targets[0].id]=ast.literal_eval(n.value)
    spec=fields['SPEC']; t=fields['THRESHOLD']; m=spec['model']
    if type(t)!=int or t!=max(1,spec['margin']*1000): raise ValueError('DET_THRESHOLD')
    if ast.dump(tree)!=ast.dump(ast.parse(det_source(spec,t))): raise ValueError('DET_NONCANONICAL_SOURCE')
    if type(m['nonlinear'])!=bool or m['learner'] not in ('ridge','huber'): raise ValueError('DET_MODEL_CONTRACT')
    if list(spec['columns'])!=list(range(len(m['mu']))): raise ValueError('DET_COLUMN_CONTRACT')
    return dict(kind='DET',mode=spec['mode'],basis='quadratic' if m['nonlinear'] else 'linear',target='decompose',native_threshold=t,programs=list(spec['programs']),params=[m['mu'],m['sd'],m['w']])

def meta_model(folder,s):
    g=s['genome']
    if not META.valid(g): raise ValueError('META_GENOME')
    p=contained(folder/s['source'],folder); src=p.read_bytes()
    if len(src)>1_000_000 or sha(src)!=s['sha256'] or src!=META.render(g).encode(): raise ValueError('META_SOURCE_MISMATCH')
    return dict(kind='META',mode=g['input'],basis=g['basis'],target=g['target'],native_threshold=max(1,g['margin']*1000),programs=list(s['programs']),params=s['state'])

class Model:
    def __init__(self,m,parser=None):
        self.m=m; self.id=sha(canonical(m)); self.threshold=max(MIN_THRESHOLD,m['native_threshold']); self.mode=m['mode']; self.basis=m['basis']; self.target=m['target']
        if m['kind'] not in ('DET','META') or self.mode not in ('RAW','DSL','COMBINED') or self.basis not in ('linear','quadratic','interaction') or self.target not in ('direct','decompose','hurdle'): raise ValueError('MODEL_ENUM')
        if type(m['native_threshold'])!=int or not 1<=m['native_threshold']<=10000: raise ValueError('MODEL_THRESHOLD')
        ps=m['programs']
        if not isinstance(ps,list) or len(ps)>16 or any(not isinstance(p,str) or len(p)>8192 for p in ps): raise ValueError('DSL_LIMIT')
        if self.mode!='RAW' and not ps: raise ValueError('EMPTY_DSL')
        if parser is None:
            sys.path.insert(0,str(QUANT)); from argon_live.programs import parse_program as parser
        self.programs=[parser(s) for s in ps] if self.mode!='RAW' else []
        self.params=[np.asarray(v,dtype=float) for v in m['params']]
        n=10 if self.mode=='RAW' else len(ps)+(10 if self.mode=='COMBINED' else 0)
        k=1+(n if self.basis=='linear' else 4*n if self.basis=='quadratic' else 2*n+min(n,12)*(min(n,12)-1)//2)
        if len(self.params)!=(5 if self.target=='hurdle' else 3) or any(not np.isfinite(v).all() for v in self.params): raise ValueError('MODEL_PARAMS')
        if self.params[0].shape!=(n,) or self.params[1].shape!=(n,) or np.any(self.params[1]<1e-8) or any(v.shape!=(k,2) for v in self.params[2:]): raise ValueError('MODEL_SHAPES')
    def matrix(self,X):
        X=np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=10 or not np.isfinite(X).all(): raise ValueError('RAW_FEATURE_CONTRACT')
        if self.mode=='RAW': return X
        cols=[]
        for p in self.programs:
            z=np.asarray(p.evaluate(X),dtype=float)
            if z.ndim==0: z=np.full(len(X),float(z))
            if z.shape!=(len(X),) or not np.isfinite(z).all(): raise ValueError('DSL_OUTPUT')
            cols.append(z)
        return np.column_stack(([X] if self.mode=='COMBINED' else [])+cols)
    def predict(self,X):
        F=self.matrix(X); mu,sd,w,*tail=self.params
        U=np.clip((F-mu)/sd,-8,8)
        if self.basis=='quadratic': U=np.column_stack((U,U**2,np.abs(U),np.tanh(U)))
        if self.basis=='interaction': U=np.column_stack((U,np.abs(U),*[U[:,i]*U[:,j] for i in range(min(U.shape[1],12)) for j in range(i+1,min(U.shape[1],12))]))
        U=np.column_stack((np.ones(len(U)),U)); z=U@w
        if self.target=='decompose':
            c=np.maximum(z[:,1],0); z=np.column_stack((z[:,0]-c,-z[:,0]-c))
        elif self.target=='hurdle':
            p=np.clip(z,0,1); z=p*np.maximum(U@tail[0],0)-(1-p)*np.maximum(U@tail[1],0)
        if not np.isfinite(z).all(): raise ValueError('PREDICTION_NONFINITE')
        return np.rint(np.clip(z,-1e6,1e6)*1000).astype(np.int64)
    def decide(self,l,s): return 1 if l>=self.threshold and l>=s else -1 if s>=self.threshold and s>l else 0
    def actions(self,X):
        l,s=self.predict(X).T; return np.where((l>=self.threshold)&(l>=s),1,np.where((s>=self.threshold)&(s>l),-1,0))

def formal_check(threshold):
    # Separate check of the decision rule, not of economic predictions.
    helper='''import cvc5,sys
from cvc5 import Kind as K
if hasattr(cvc5,'TermManager'):
 t=cvc5.TermManager(); s=cvc5.Solver(t)
else:
 s=cvc5.Solver(); t=s
s.setLogic('QF_LIA'); f=t.mkTerm; l=t.mkConst(t.getIntegerSort(),'l'); r=t.mkConst(t.getIntegerSort(),'r'); h=t.mkInteger(int(sys.argv[1])); z=t.mkInteger(0); p=t.mkInteger(1); n=t.mkInteger(-1)
a=f(K.ITE,f(K.AND,f(K.GEQ,l,h),f(K.GEQ,l,r)),p,f(K.ITE,f(K.AND,f(K.GEQ,r,h),f(K.GT,r,l)),n,z))
s.assertFormula(f(K.OR,f(K.AND,f(K.EQUAL,a,p),f(K.OR,f(K.LT,l,h),f(K.LT,l,r))),f(K.AND,f(K.EQUAL,a,n),f(K.OR,f(K.LT,r,h),f(K.LEQ,r,l))),f(K.AND,f(K.EQUAL,a,z),f(K.OR,f(K.GEQ,l,h),f(K.GEQ,r,h))),f(K.AND,f(K.DISTINCT,a,p),f(K.DISTINCT,a,n),f(K.DISTINCT,a,z))))
print(s.checkSat())'''
    for p in dict.fromkeys([str(QUANT/'.venv/bin/python'),sys.executable,str(ROOT/'.venv-cvc5-v2/bin/python'),str(ROOT/'.venv/bin/python')]):
        if not Path(p).exists(): continue
        try:
            r=subprocess.run([p,'-c',helper,str(threshold)],capture_output=True,text=True,timeout=12)
            if r.returncode==0 and r.stdout.strip()=='unsat': return True
            if r.returncode==0 and r.stdout.strip()=='sat': return False
        except (OSError,subprocess.TimeoutExpired): pass
    return False

def baseline():
    folder=ROOT/'DETERMINISTIC_V2_1/runs/1797318061494522713'; state=read(folder/'frozen.json')
    if state['policy_sha256']!=BASELINE_HASH: raise ValueError('BASELINE_HASH_CHANGED')
    return det_model(folder,state)

def discover():
    # Read only the completed promotion artifacts emitted by the original engines.
    out=[]
    for kind,root,marker in [('DET',ROOT/'DETERMINISTIC_V2_1','paper_qualified.json'),('META',ROOT/'META_DEVELOPER_V3','RESEARCH_CHAMPION.json')]:
        try:
            record=read(root/marker)
            if kind=='DET':
                state={k:v for k,v in record.items() if k!='forward'}; folder=contained(state['folder'],root/'runs'); report=read(folder/'forward.json'); code=read(folder/'code_review.json')
                if read(folder/'frozen.json')!=state or report!=record['forward'] or not (report['complete'] is True and report['qualified'] is True and state['history']['qualified_history'] is True and code['formal_pass'] is True and code['policy_sha256']==state['policy_sha256'] and proof_ok(state['formal'])): raise ValueError('DET_NATIVE_GATE')
                m=det_model(folder,state)
            else:
                state=record['frozen']; folder=contained(state['folder'],root/'runs'); report=read(folder/'FORWARD.json')
                if read(folder/'FROZEN.json')!=state or report!=record['forward'] or not (report['complete'] is True and report['accepted'] is True and state['history']['qualified'] is True and proof_ok(state['formal'])): raise ValueError('META_NATIVE_GATE')
                if state['controller_sha256']!=sha((root/'engine.py').read_bytes()) or state['base_sha256']!=sha((ROOT/'DETERMINISTIC_V2_1/engine.py').read_bytes()): raise ValueError('META_CONTROLLER_HASH')
                m=meta_model(folder,state['models']['challenger'])
            if not (0<float(state['start'])<float(state['end'])<=time.time()): raise ValueError('NATIVE_WINDOW_NOT_CLOSED')
            if report.get('actual_live_fills') is not False or report.get('real_orders')!=0: raise ValueError('NATIVE_REPORT_CONTRACT')
            model=Model(m)
            out.append(dict(id=model.id,model=m,origin=kind,source_folder=str(folder),native_report_sha256=sha(canonical(report)),native_end=state['end']))
        except FileNotFoundError: pass
        except Exception as e: log('CANDIDATE_NOT_ADMITTED',origin=kind,error=type(e).__name__,reason=str(e)[:400])
    return out

def archive_window(start,end):
    now=time.time()
    with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=10) as db:
        db.execute('PRAGMA query_only=ON'); db.execute('BEGIN')
        watermark=db.execute('SELECT max(ts) FROM labels WHERE resolved<=?',(now,)).fetchone()[0]
        rows=db.execute('SELECT symbol,ts,resolved,payload FROM labels WHERE ts>=? AND ts<? AND resolved<=? ORDER BY ts,symbol LIMIT ?',(start,end,now,MAX_ROWS+1)).fetchall()
    if len(rows)>MAX_ROWS: raise ValueError('WINDOW_TOO_LARGE_NO_TRUNCATION')
    if not rows: return None,watermark
    t=[]; d=[]; sy=[]; x=[]; y=[]; b=[]; seen=set()
    for s,ts,rs,p in rows:
        r=json.loads(p)
        if s!=r['symbol'] or abs(ts-r['ts'])>1e-6 or abs(rs-r['resolved_ts'])>1e-6 or (s,ts) in seen or not start<=ts<end or not ts<rs<=now: raise ValueError('ARCHIVE_ROW_CONTRACT')
        seen.add((s,ts)); t.append(ts); d.append(rs); sy.append(s); x.append(r['features']); y.append([r['long_stress_bps'],r['short_stress_bps']]); b.append([r['long_base_bps'],r['short_base_bps']])
    T,Dd,S,X,Y,B=np.asarray(t),np.asarray(d),np.asarray(sy),np.asarray(x,float),np.asarray(y,float),np.asarray(b,float)
    if X.shape!=(len(t),10) or not all(np.isfinite(z).all() for z in (T,Dd,X,Y,B)) or np.any(Y>B+1e-7): raise ValueError('ARCHIVE_NUMERIC_CONTRACT')
    return (T,Dd,S,X,Y,B),watermark

def replay(data,action,start,end):
    T,Dd,S,X,Y,B=data; trades=[]; until=-math.inf; folds={}
    # One position; no cross-market concurrent fills, no future ranking. Keep
    # only entries with the full nominal hold within the preregistered window.
    for i in np.flatnonzero(action):
        t=float(T[i]); due=max(float(Dd[i]),t+HOLD)
        if t<until or due>end: continue
        j=0 if action[i]==1 else 1; v=float(Y[i,j])-EXTRA_BPS; b=float(B[i,j]); until=due
        f=int((t-start)//FOLD); folds[f]=folds.get(f,0.)+v; trades.append((t,str(S[i]),v,b))
    z=np.array([r[2] for r in trades]); net=float(z.sum()); gain=float(z[z>0].sum()); loss=float(-z[z<0].sum()); equity=np.r_[0.,np.cumsum(z)]
    return dict(trades=len(trades),stress=net,base=float(sum(r[3] for r in trades)),pf=gain/loss if loss else None,positive_folds=sum(v>0 for v in folds.values()),negative_folds=sum(v<0 for v in folds.values()),blocks=len({int((r[0]-start)//HOLD) for r in trades}),symbols=len({r[1] for r in trades}),best_removed=net-max(0.,float(z.max())) if len(z) else 0.,drawdown=float(np.max(np.maximum.accumulate(equity)-equity)),fold_net={str(k):v for k,v in folds.items()})

def gate(m):
    return bool(m['trades']>=MIN_TRADES and m['stress']>0 and m['base']>0 and m['best_removed']>0 and (m['pf'] is None or m['pf']>=MIN_PF) and m['positive_folds']>=3 and m['negative_folds']<=m['positive_folds'] and m['blocks']>=8 and m['symbols']>=5 and m['drawdown']<=2*m['stress'])

def evaluate_batch(batch,data,parser=None):
    T=data[0]; X=data[3]; start=batch['start']; end=batch['end']; coverage=len(set(np.floor((T-start)/HOLD).astype(int)))
    reports={}
    base=Model(batch['baseline'],parser); reports['baseline']=replay(data,base.actions(X),start,end)
    for c in batch['candidates']:
        model=Model(c['model'],parser)
        if model.id!=c['id']: raise ValueError('BATCH_MODEL_HASH')
        reports[c['id']]=replay(data,model.actions(X),start,end)
    ok=[c for c in batch['candidates'] if gate(reports[c['id']]) and ((batch.get('bootstrap') is True and c['id']==base.id) or (reports[c['id']]['stress']>max(0.,reports['baseline']['stress']) and reports[c['id']]['stress']-.25*reports[c['id']]['drawdown']>max(0.,reports['baseline']['stress']-.25*reports['baseline']['drawdown'])))]
    if coverage<math.ceil(MIN_COVERAGE*(end-start)/HOLD): ok=[]
    ok.sort(key=lambda c:(reports[c['id']]['stress']-.25*reports[c['id']]['drawdown'],c['id']),reverse=True)
    return dict(coverage=coverage,rows=len(T),metrics=reports,eligible=[c['id'] for c in ok],winner=ok[0] if ok else None,extra_stress_bps=EXTRA_BPS,actual_live_fills=False)

# Preregister at most two candidates (one per engine) before fresh data exists.
# No model can be admitted from the same independent window twice.
def config():
    return dict(window=WINDOW,extra_bps=EXTRA_BPS,min_trades=MIN_TRADES,min_threshold=MIN_THRESHOLD,coverage=MIN_COVERAGE,min_pf=MIN_PF,max_positions=1,hold=HOLD,ttl=TTL,validator_sha256=sha(Path(__file__).read_bytes()),dsl_sha256=sha((QUANT/'argon_live/programs.py').read_bytes()))

def watch_once():
    pending=STORE/'pending.json'; seenpath=STORE/'tested.json'; active=STORE/'approved.json'; now=time.time()
    seen=read(seenpath) if seenpath.exists() else {}
    if pending.exists():
        envelope=read(pending); batch=envelope['batch']; bid=sha(canonical(batch))
        if bid!=envelope['sha256']: raise ValueError('BATCH_MUTATED')
        if batch['config']!=config(): raise ValueError('VALIDATION_CONFIG_CHANGED')
        if now<batch['end']+FINAL_GRACE:
            log('INDEPENDENT_SHADOW_PENDING',batch=bid[:12],start=batch['start'],end=batch['end'],remaining_seconds=round(batch['end']+FINAL_GRACE-now)); return
        # Freeze the first complete result, including after a solver failure or restart.
        dst=STORE/'batches'/bid; dst.mkdir(parents=True,exist_ok=True)
        if (dst/'report.json').exists():
            if read(dst/'batch.json')!=envelope: raise ValueError('FINAL_BATCH_MISMATCH')
            report=read(dst/'report.json')
        else:
            data,wm=archive_window(batch['start'],batch['end'])
            if wm is None or wm<batch['end']:
                log('ARCHIVE_WATERMARK_WAIT',watermark=wm,end=batch['end']); return
            report=evaluate_batch(batch,data) if data is not None else dict(winner=None,eligible=[],rows=0,coverage=0,metrics={},actual_live_fills=False)
            write(dst/'batch.json',envelope); write(dst/'report.json',report)
        w=report['winner']
        if w and not formal_check(max(MIN_THRESHOLD,w['model']['native_threshold'])):
            log('PROMOTION_FORMAL_BLOCKED',id=w['id']); return
        if w:
            prev=read(active) if active.exists() else None
            if prev and prev.get('batch_sha256')==bid:
                log('ALREADY_PROMOTED',id=w['id'])
            else:
                manifest=dict(model=w['model'],id=w['id'],origin=w['origin'],batch_sha256=bid,report_sha256=sha(canonical(report)),approved_at=now,expires_at=now+TTL,threshold=max(MIN_THRESHOLD,w['model']['native_threshold']),formal='unsat',previous_id=prev['id'] if prev else None)
                write(active,manifest); log('MODEL_APPROVED',id=w['id'],origin=w['origin'],expires_at=manifest['expires_at'],metrics=report['metrics'][w['id']])
        else: log('NO_PROMOTION',report=report)
        for c in batch['candidates']: seen[c['id']]=dict(batch=bid,outcome='APPROVED' if w and c['id']==w['id'] else 'REJECTED')
        write(seenpath,seen); pending.unlink(); return
    candidates=[c for c in discover() if c['id'] not in seen]
    if not candidates:
        log('WAIT_NATIVE_QUALIFIED',tested=len(seen)); return
    # Compare to the last approved model, even if its trading authorization expired.
    base=read(active)['model'] if active.exists() else baseline()
    # Do not test a copy of the incumbent as its own challenger.
    candidates=[c for c in candidates if not active.exists() or c['id']!=sha(canonical(base))]
    if not candidates: log('NO_NEW_DISTINCT_CANDIDATE'); return
    start=time.time()+5; batch=dict(start=start,end=start+WINDOW,baseline=base,candidates=candidates,bootstrap=not active.exists(),config=config())
    write(pending,dict(batch=batch,sha256=sha(canonical(batch)))); log('INDEPENDENT_SHADOW_FROZEN',candidates=[dict(id=c['id'],origin=c['origin']) for c in candidates],start=start,end=batch['end'])

def approved():
    p=STORE/'approved.json'
    if not p.exists(): return None
    a=read(p); t=time.time(); bid=a['batch_sha256']
    if len(bid)!=64 or any(c not in '0123456789abcdef' for c in bid): raise ValueError('INVALID_BATCH_ID')
    if not a['approved_at']<=t<a['expires_at'] or abs(a['expires_at']-a['approved_at']-TTL)>1e-6: return None
    folder=STORE/'batches'/bid; env=read(folder/'batch.json'); report=read(folder/'report.json')
    if sha(canonical(env['batch']))!=bid or env['sha256']!=bid or sha(canonical(report))!=a['report_sha256']: raise ValueError('APPROVAL_HASH')
    w=report['winner']; batch=env['batch']; model=Model(a['model'])
    if batch['config']!=config() or not w or w['id']!=a['id'] or w['model']!=a['model'] or model.id!=a['id'] or not any(c==w for c in batch['candidates']) or a['origin']!=w['origin'] or a['formal']!='unsat' or a['threshold']!=model.threshold or a['approved_at']<batch['end']+FINAL_GRACE or not gate(report['metrics'][a['id']]) or report['coverage']<math.ceil(MIN_COVERAGE*WINDOW/HOLD) or report['actual_live_fills'] is not False: raise ValueError('APPROVAL_CONTRACT')
    return a

# The original V5 and continuous.py are never edited. Use exact source hash,
# replace only model loader/scoring and expiry, then execute the pinned trusted
# template in a private module. Broker, HistoryTracker and journal unchanged.
def execution_module(model,expires_at):
    p=LIVE/'real_v5.py'; src=p.read_bytes()
    if sha(src)!=V5_HASH: raise ValueError('LOCAL_V5_HASH_MISMATCH')
    text=src.decode(); begin=text.index('    state=json.loads(FROZEN.read_text());'); end=text.index('    settings=SimpleNamespace',begin)
    replacement="    state={'end': _entry_expiry, 'policy_sha256': _promoted_model.id}\n    mod={'THRESHOLD':_promoted_model.threshold,'decide':_promoted_model.decide}\n    if time.time()>=state['end']: raise RuntimeError('PROMOTED_WINDOW_EXPIRED')\n"
    text=text[:begin]+replacement+text[end:]
    old="features=np.column_stack([raw]+[p.evaluate(raw) for p in programs]); l,r=map(int,mod['predict'](features)[0]); count+=1"
    assert text.count(old)==1
    text=text.replace(old,"l,r=map(int,_promoted_model.predict(raw)[0]); count+=1")
    text=text.replace('forward_qualified=False,execution_version=5','forward_qualified=True,execution_version=5')
    text=text.replace("while time.monotonic()-start<scan_seconds and time.time()<state['end']:","while time.monotonic()-start<scan_seconds and time.time()<state['end'] and not _stop_requested():")
    text=text.replace("if not broker.open(s,inst[s],b,action,expiry):","if _stop_requested(): break\n            if not broker.open(s,inst[s],b,action,expiry):")
    m=types.ModuleType('promotion_v5_adapter'); sys.modules[m.__name__]=m; m.__dict__.update(_entry_expiry=expires_at-HOLD-30,_promoted_model=model,_stop_requested=lambda:(STORE/'STOP_LIVE').exists() or (STORE/'LIVE_RISK_HALT.json').exists()); exec(compile(text,str(p),'exec'),m.__dict__)
    return m

def realized(j):
    # Actual fills, signed USDT fees; no funding or account ledger reconciliation.
    if j['state']!='FLAT': return None
    order=j['orders']; entry=order[0]['exchange_order']; exits=[o['exchange_order'] for o in order[1:]]
    q=D(j['filled']); px=D(entry['avgPx']); notional=D(j['actual_entry_notional']); face=notional/(q*px)
    if not all(v.is_finite() and v>0 for v in (q,px,notional,face)): raise ValueError('PNL_INPUT')
    gross=D(0); fees=D(0)
    for o in [entry]+exits:
        filled=D(o['accFillSz'])
        if filled==0: continue
        if o.get('feeCcy')!='USDT': raise ValueError('UNRECONCILED_FEE_CURRENCY')
        fee=D(o['fee'])
        if not fee.is_finite(): raise ValueError('INVALID_FEE')
        fees+=fee
    for o in exits:
        filled=D(o['accFillSz'])
        if filled==0: continue
        p=D(o['avgPx'])
        if not p.is_finite() or p<=0: raise ValueError('INVALID_EXIT_PRICE')
        gross+=D(j['action'])*filled*face*(p-px)
    return gross+fees

def risk_check(archive,cont):
    outcomes=[]
    for p in sorted(archive.glob('*.json')):
        j=read(p)
        if not j.get('promotion_model_id'): continue
        j=cont.validated_journal(p); pnl=realized(j)
        if pnl is not None: outcomes.append(pnl)
    net=sum(outcomes,D(0)); eq=D(0); peak=D(0); dd=D(0); streak=0
    for pnl in outcomes:
        eq+=pnl; peak=max(peak,eq); dd=max(dd,peak-eq); streak=streak+1 if pnl<0 else 0
    # Cumulative loss guard across promoted models; no auto reset. Drawdown and
    # realized loss limits are AFTER fills, not guaranteed pretrade loss caps.
    allowed=net>-LOSS_LIMIT and dd<LOSS_LIMIT and streak<MAX_CONSEC_LOSSES
    return allowed,dict(completed=len(outcomes),net_ex_funding=str(net),drawdown_ex_funding=str(dd),consecutive_losses=streak)

def live_loop(stop):
    path=LIVE/'continuous.py'
    if sha(path.read_bytes())!=CONT_HASH: raise ValueError('LOCAL_CONTINUOUS_HASH_MISMATCH')
    cont=imported(path,'promotion_cont_reference'); archive=LIVE/'continuous_journals'; last_wait=0
    while not stop.is_set():
        if (STORE/'STOP_LIVE').exists(): log('PROMOTION_LIVE_STOPPED_FLAT_OR_UNVERIFIED'); return
        a=approved()
        if a is None or a['expires_at']-time.time()<HOLD+90:
            if time.time()-last_wait>=60: log('LIVE_WAIT_QUALIFIED_MODEL'); last_wait=time.time()
            stop.wait(10); continue
        with (LIVE/'real.lock').open('a') as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                if time.time()-last_wait>=60: log('LIVE_WAIT_EXISTING_MOTOR_LOCK'); last_wait=time.time()
                stop.wait(10); continue
            # Re-read after acquiring exclusive lock; current continuous process
            # remains untouched until it releases the lock itself.
            a=approved()
            if a is None or a['expires_at']-time.time()<HOLD+90: continue
            m=Model(a['model']); v=execution_module(m,a['expires_at']); broker=v.Broker()
            # A pending/ambiguous journal stops the process; never clear it.
            cont.settle(v,broker,archive)
            allowed,risk=risk_check(archive,cont); log('PROMOTED_RISK_STATUS',**risk)
            if not allowed: write(STORE/'LIVE_RISK_HALT.json',risk); log('LIVE_RISK_HALT',**risk); return
            if (STORE/'LIVE_RISK_HALT.json').exists(): log('LIVE_RISK_LATCHED'); return
            seconds=min(1800,int(a['expires_at']-time.time()-HOLD-30))
            if seconds<60: continue
            broker.j.update(promotion_model_id=m.id,promotion_batch=a['batch_sha256'])
            log('PROMOTED_LIVE_CYCLE',model_id=m.id,origin=a['origin'],scan_seconds=seconds,expiry=a['expires_at'])
            asyncio.run(v.run(broker,seconds))
            j=cont.settle(v,broker,archive)
            if j and j.get('promotion_model_id')!=m.id: raise ValueError('JOURNAL_MODEL_ID_MISMATCH')
            if j and j.get('state')=='FLAT': log('PROMOTED_REAL_RESULT',model_id=m.id,net_ex_funding=str(realized(j)),funding_reconciled=False)
            allowed,risk=risk_check(archive,cont); log('PROMOTED_RISK_STATUS',**risk)
            if not allowed: write(STORE/'LIVE_RISK_HALT.json',risk); log('LIVE_RISK_HALT',**risk); return
        stop.wait(2)

def watch_loop(stop):
    while not stop.is_set():
        try: watch_once()
        except Exception as e: log('WATCH_ERROR_FAIL_CLOSED',error=type(e).__name__,reason=str(e)[:500])
        stop.wait(60)

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--watch',action='store_true'); g.add_argument('--real',action='store_true'); g.add_argument('--selftest',action='store_true'); args=p.parse_args(); load_references()
    if args.selftest:
        from selftest import run; run(sys.modules[__name__]); return
    STORE.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (STORE/'service.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop=threading.Event(); log('PROMOTION_SERVICE_START',real=args.real,model_source='NATIVE_COMPLETED_GATE_THEN_FRESH_INDEPENDENT_SHADOW',window_seconds=WINDOW,min_threshold_bps=MIN_THRESHOLD/1000,original_engines_modified=False)
        if args.watch:
            try: watch_loop(stop)
            except KeyboardInterrupt: stop.set()
        else:
            t=threading.Thread(target=watch_loop,args=(stop,),daemon=True); t.start()
            try: live_loop(stop)
            except KeyboardInterrupt: log('INTERRUPTED_CHECK_OKX_AND_JOURNAL')
            except Exception as e: log('LIVE_HALTED_CHECK_OKX_AND_JOURNAL',error=type(e).__name__,reason=str(e)[:500]); raise
            finally: stop.set(); t.join(timeout=15)
if __name__=='__main__': main()
