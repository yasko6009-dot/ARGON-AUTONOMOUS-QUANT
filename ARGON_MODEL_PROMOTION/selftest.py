"""Synthetic and mock tests. No credentials, network or market orders."""
import ast, hashlib, json, tempfile, time, sqlite3, itertools, sys, types, asyncio, shutil
from pathlib import Path
from unittest.mock import patch, Mock
from decimal import Decimal
import numpy as np

def run(p):
    prog=p.imported(p.REF/'programs.py','test_programs')
    parser=prog.parse_program
    rng=np.random.default_rng(561)
    X=rng.normal(size=(150,10)); X[:,9]=100
    sources=['(lambda (imbalance $0))','(lambda (mneg (ret1 $0)))','(lambda (madd (ret3 $0) (microprice $0)))']
    refdet=p.imported(p.REF/'ARGON_DETERMINISTIC_V2_1.py','test_det')
    tests=0
    def ok(label):
        nonlocal tests
        tests+=1; print('PASS',label,flush=True)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        for mode,nonlinear in itertools.product(['RAW','DSL','COMBINED'],[False,True]):
            ps=[] if mode=='RAW' else sources; Z=np.column_stack([parser(z).evaluate(X) for z in ps]) if ps else np.empty((len(X),0)); F=refdet.features(X,Z,mode)
            n=F.shape[1]; w=rng.normal(size=(1+n*(4 if nonlinear else 1),2)).tolist(); m=dict(mu=F.mean(0).tolist(),sd=np.maximum(F.std(0),1e-8).tolist(),w=w,nonlinear=nonlinear,learner='huber')
            # Generate source using the exact archived research engine.
            mod,h=refdet.emit(root,m,10,ps,mode,list(range(n))); obj=p.det_model(root,{'policy_sha256':h}); model=p.Model(obj,parser)
            np.testing.assert_array_equal(model.predict(X),mod.predict(F)); np.testing.assert_array_equal(model.actions(X),[mod.decide(*v) for v in mod.predict(F)])
            ok('DET parity '+mode+' '+str(nonlinear))
        source=(root/'policy.py').read_bytes()+b'\nraise RuntimeError("injected")\n'; (root/'policy.py').write_bytes(source)
        try: p.det_model(root,{'policy_sha256':p.sha(source)})
        except ValueError: ok('injected candidate code refused even with matching hash')
        else: raise AssertionError('injected code accepted')
        for mode,basis,target in itertools.product(['RAW','DSL','COMBINED'],['linear','quadratic','interaction'],['direct','decompose','hurdle']):
            g=dict(input=mode,basis=basis,target=target,learner='ridge',reg=100.,lookback=0,margin=10)
            ps=[] if mode=='RAW' else sources; z=np.column_stack([parser(v).evaluate(X) for v in ps]) if ps else np.empty((len(X),0)); F=p.META.inputs(X,z,mode)
            mod,src=p.META.module(g); y=rng.normal(0,100,(len(X),2)); state=mod.train(F,y,np.arange(len(X),dtype=float)); f=root/'learner.py'; f.write_text(src)
            obj=p.meta_model(root,dict(genome=g,source=f.name,sha256=p.sha(f.read_bytes()),state=[v.tolist() for v in state],programs=ps)); model=p.Model(obj,parser)
            expected=np.rint(np.clip(mod.predict(F,state),-1e6,1e6)*1000).astype(np.int64); np.testing.assert_array_equal(model.predict(X),expected); np.testing.assert_array_equal(model.actions(X),p.META.actions(mod.predict(F,state),10)); ok('META parity '+mode+' '+basis+' '+target)
        # Numerical fixture: 72 nonoverlapping 300-second entries, 24 folds.
        n=72; start=1000.; end=start+p.WINDOW; t=start+np.arange(n)*300; d=t+300; sy=np.array(['S'+str(i%9) for i in range(n)]); x=np.zeros((n,10)); x[:,9]=100; y=np.column_stack((np.full(n,30.),np.full(n,-50.))); b=y+5
        m=dict(kind='DET',mode='RAW',basis='linear',target='direct',native_threshold=10000,programs=[],params=[np.zeros(10).tolist(),np.ones(10).tolist(),np.vstack(([20.,-20.],np.zeros((10,2)))).tolist()]); zero=json.loads(json.dumps(m)); zero['params'][2][0]=[0.,0.]; model=p.Model(m,parser); ident=model.id; c=dict(id=ident,model=m,origin='DET'); batch=dict(start=start,end=end,baseline=zero,candidates=[c],bootstrap=False)
        data=(t,d,sy,x,y,b); report=p.evaluate_batch(batch,data,parser); assert report['winner']==c and report['metrics'][ident]['trades']==72; assert p.sha(p.canonical(report))==p.sha(p.canonical(json.loads(p.canonical(report)))); ok('prospective report canonical hash and qualification')
        # Dominant trade, missing time coverage, incumbent tie, extra cost failure.
        bad=y.copy(); bad[:,0]=-6; bad[0,0]=1000; assert not p.evaluate_batch(batch,(t,d,sy,x,bad,bad+5),parser)['winner']; ok('single lucky outlier rejected')
        assert not p.evaluate_batch(batch,tuple(v[:20] for v in data),parser)['winner']; ok('insufficient coverage rejected')
        assert not p.evaluate_batch(dict(batch,baseline=m),data,parser)['winner']; ok('incumbent tie rejected')
        assert p.evaluate_batch(dict(batch,baseline=m,bootstrap=True),data,parser)['winner']==c; ok('first model independently qualifies against cash')
        assert not p.evaluate_batch(batch,(t,d,sy,x,np.full((n,2),4.),np.full((n,2),8.)),parser)['winner']; ok('added stress cost enforced')
        duplicate=np.repeat(np.arange(n),2); t2=t[duplicate]; data2=(t2,d[duplicate],sy[duplicate],x[duplicate],y[duplicate],b[duplicate]); assert p.replay(data2,np.ones(2*n),start,end)['trades']==72; ok('no simultaneous positions')
        # Read-only database contract.
        db=root/'test.sqlite3'; con=sqlite3.connect(db); con.execute('create table labels(symbol text, ts real, resolved real, payload text)')
        now=time.time(); ts=now-600; r=dict(symbol='TEST',ts=ts,resolved_ts=ts+300,features=[0]*10,long_stress_bps=1,short_stress_bps=-2,long_base_bps=3,short_base_bps=0); con.execute('insert into labels values(?,?,?,?)',('TEST',ts,ts+300,json.dumps(r))); con.commit(); con.close()
        h=p.sha(db.read_bytes())
        with patch.object(p,'DB',db):
            a,wm=p.archive_window(ts-1,ts+1); assert len(a[0])==1 and wm==ts
        assert h==p.sha(db.read_bytes()); ok('SQLite read-only and payload validation')
        # Hash-pinned V5 adapter: exact broker code inherited, arbitrary changes rejected.
        live=root/'live'; live.mkdir(); (live/'real_v5.py').write_bytes((p.REF/'ARGON_LIVE_MICRO_REAL_V5.py').read_bytes())
        with patch.object(p,'LIVE',live):
            v=p.execution_module(model,time.time()+3600); assert v.CAP==Decimal('.50') and v.HOLD==300; v.selftest()
            # On the user's computer use the installed research engine. In the
            # build sandbox use the exact archived market.py, a type-only
            # Settings stub, and the original DSL; no public connection.
            if (p.QUANT/'argon_live/market.py').exists():
                v.history_selftest(); ok('V5 history regression against installed research')
            else:
                pkg=root/'fixture'; ap=pkg/'argon_live'; ap.mkdir(parents=True); (ap/'__init__.py').write_text(''); (ap/'config.py').write_text('class Settings: pass\n')
                for filename in ('market.py','programs.py'): shutil.copyfile(p.REF/filename,ap/filename)
                sys.path.insert(0,str(pkg)); v.SRC=pkg; v.history_selftest(); ok('V5 history regression against archived research source')
            ok('V5 mocked broker regression on adapted module')
            from argon_live.market import Book,Instrument
            import argon_live.market as market
            sym='TEST-USDT-SWAP'; inst=Instrument(sym,'TEST','USDT','TEST',1.,1.,.01,.01)
            class FakeFeed:
                def __init__(self,settings,instruments,queue): self.q=queue; self.dropped_events=0; self.task=None
                async def start(self):
                    async def send():
                        for _ in range(20):
                            self.q.put_nowait(types.SimpleNamespace(value=Book(sym,int(time.time()*1000),((1.,10.),),((1.001,12.),),time.monotonic())))
                            await asyncio.sleep(.15)
                    self.task=asyncio.create_task(send())
                async def stop(self):
                    if self.task:
                        self.task.cancel(); await asyncio.gather(self.task,return_exceptions=True)
            class FakeHistory:
                def __init__(self,*a): self.last={sym:0}; self.warm={sym}; self.sparse=set()
                def update(self,b,c,e): return np.r_[np.zeros(9),100.]
            broker=Mock(); broker.j={'state':'NO_FILL'}; broker.open.return_value=True
            with patch.object(market,'MarketFeed',FakeFeed),patch.object(market,'load_instruments',return_value={sym:inst}),patch.object(v,'HistoryTracker',FakeHistory),patch.object(v,'RECHECK_SECONDS',.01):
                asyncio.run(v.run(broker,4)); assert broker.open.call_count==1 and broker.open.call_args.args[3]==1 and broker.prepare.call_count==1
            ok('adapted V5 async signal-to-entry path, fake exchange only')
            (live/'real_v5.py').write_text('raise RuntimeError("bad")')
            try: p.execution_module(model,time.time()+3600)
            except ValueError: ok('modified live source blocked')
            else: raise AssertionError('modified source accepted')
        # PnL and persistent risk ledger using original supervisor validation.
        cont=p.imported(p.REF/'ARGON_LIVE_CONTINUOUS.py','test_cont'); cont.selftest(); ok('original continuous journal regression')
        def order(side,kind,q,px,fee,reduce=False): return dict(request=dict(side=side,ordType=kind,instId='TEST',reduceOnly=reduce),state='TERMINAL',exchange_order=dict(state='filled',accFillSz=q,avgPx=px,fee=fee,feeCcy='USDT'))
        j=dict(state='FLAT',symbol='TEST',action=-1,filled='7',actual_entry_notional='0.42469',promotion_model_id=ident,orders=[order('sell','ioc','7','0.06067','-0.000212345'),order('buy','market','7','0.05989857','-0.000209645',True)])
        assert abs(p.realized(j)-Decimal('0.00497802'))<Decimal('0.0000001'); ok('actual short fills and signed fees')
        ar=root/'archive'; ar.mkdir(); p.write(ar/'001.json',j); assert p.risk_check(ar,cont)[0]
        badj=json.loads(json.dumps(j)); badj['orders'][1]['exchange_order']['avgPx']='0.08000'; p.write(ar/'002.json',badj); assert not p.risk_check(ar,cont)[0]; ok('persistent realized loss halt')
        # Manifest integrity, missing approval, expiry and tampering.
        store=root/'store'; store.mkdir(); batch=dict(batch,start=time.time()-p.WINDOW-p.FINAL_GRACE-5,end=time.time()-p.FINAL_GRACE-5,config={'fixture':True}); bid=p.sha(p.canonical(batch)); dst=store/'batches'/bid; dst.mkdir(parents=True)
        p.write(dst/'batch.json',dict(batch=batch,sha256=bid)); p.write(dst/'report.json',report); now=time.time(); a=dict(model=m,id=ident,origin='DET',batch_sha256=bid,report_sha256=p.sha(p.canonical(report)),approved_at=now,expires_at=now+p.TTL,threshold=10000,formal='unsat')
        with patch.object(p,'STORE',store),patch.object(p,'config',return_value={'fixture':True}),patch.object(p,'Model',side_effect=lambda obj: model if obj==m else None):
            assert p.approved() is None; p.write(store/'approved.json',a); assert p.approved()['id']==ident; ok('approved manifest verified')
            p.write(store/'approved.json',dict(a,expires_at=now-1)); assert p.approved() is None; ok('expired manifest cannot trade')
            p.write(store/'approved.json',dict(a,report_sha256='0'*64))
            try: p.approved()
            except ValueError: ok('tampered report hash blocks trading')
            else: raise AssertionError('tampered report accepted')
    print('PROMOTION_SELFTEST_OK',tests,'(no real API, cvc5 runtime checked only on actual promotion)')
