#!/usr/bin/env python3
"""One-shot, long-only real-order execution experiment. Not a profitability test."""
import argparse, asyncio, hashlib, json, math, os, sys, time, uuid, fcntl
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from types import SimpleNamespace

ROOT=Path.home()/"ARGON_OPEN_DEVELOPER"/"DETERMINISTIC_V2_1"
SRC=Path.home()/"ARGON_AUTONOMOUS_QUANT"
RUN=Path.home()/"ARGON_LIVE_MICRO"
FROZEN=ROOT/"runs"/"1797318061494522713"/"frozen.json"
CAP=Decimal('0.50'); TARGET=Decimal('0.49'); HOLD=300
JOURNAL=RUN/'REAL_ORDER_JOURNAL.json'
D=Decimal

def log(event, **kw):
    print(json.dumps(dict(event=event, **kw),default=str,allow_nan=False),flush=True)

def qty_for(face,price,lot,minimum,depth):
    face,price,lot,minimum,depth=map(lambda x:D(str(x)),(face,price,lot,minimum,depth))
    if min(face,price,lot,minimum,depth)<=0: return D(0)
    q=(min(TARGET/(face*price),depth)/lot).to_integral_value(rounding=ROUND_DOWN)*lot
    return q if q>=minimum and q*face*price<=CAP else D(0)

def save(j):
    temp=JOURNAL.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(j,f,default=str,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(temp,JOURNAL)

def rows(result):
    if str(result.get('code'))!='0': raise RuntimeError('OKX_REQUEST_FAILED')
    return result['data']

class Broker:
    def __init__(self):
        import ccxt
        self.ex=ccxt.okx(dict(apiKey=os.environ['OKX_API_KEY'],secret=os.environ['OKX_SECRET_KEY'],password=os.environ['OKX_PASSPHRASE'],enableRateLimit=True,timeout=10000,options={'defaultType':'swap'}))
        self.j={'state':'PREFLIGHT','orders':[]}
    def positions(self):
        return [r for r in rows(self.ex.private_get_account_positions({'instType':'SWAP'})) if D(r.get('pos') or '0')!=0]
    def preflight(self):
        cfg=rows(self.ex.private_get_account_config())[0]
        if cfg.get('posMode')!='net_mode': raise RuntimeError('NET_MODE_REQUIRED_NO_AUTO_CHANGE')
        if self.positions(): raise RuntimeError('EXISTING_SWAP_POSITION')
        if rows(self.ex.private_get_trade_orders_pending({'instType':'SWAP'})): raise RuntimeError('EXISTING_SWAP_ORDER')
        b=rows(self.ex.private_get_account_balance({'ccy':'USDT'}))[0]
        usdt=next(r for r in b['details'] if r['ccy']=='USDT')
        if D(usdt.get('availBal') or '0')<CAP: raise RuntimeError('INSUFFICIENT_AVAILABLE_BALANCE')
        log('ACCOUNT_READY',available_usdt=usdt.get('availBal'),position_mode=cfg['posMode'],account_level=cfg.get('acctLv'))
    def order(self,symbol,side,qty,px=None):
        cid='arg'+uuid.uuid4().hex[:28]
        req={'instId':symbol,'tdMode':'isolated','posSide':'net','side':side,'ordType':'ioc' if px is not None else 'market','sz':format(qty,'f'),'clOrdId':cid}
        if px is not None: req['px']=format(px,'f')
        else: req['reduceOnly']=True
        record={'request':req,'state':'SUBMIT_UNKNOWN'}; self.j['orders'].append(record); save(self.j)
        log('SUBMIT_REAL_ORDER',symbol=symbol,side=side,contracts=qty,client_id=cid)
        try:
            ack=rows(self.ex.private_post_trade_order(req))[0]
            record['ack']=ack; save(self.j)
        except Exception as e:
            log('ORDER_ACK_UNCERTAIN',error_type=type(e).__name__,client_id=cid)
        # Never resubmit on ambiguous acknowledgement. Look up the unique client ID.
        for _ in range(15):
            try:
                data=rows(self.ex.private_get_trade_order({'instId':symbol,'clOrdId':cid}))
                if data:
                    r=data[0]; record['exchange_order']=r; save(self.j)
                    if r.get('state') in ('filled','canceled','mmp_canceled'):
                        record['state']='TERMINAL'; save(self.j)
                        log('ORDER_TERMINAL',client_id=cid,state=r['state'],filled=r.get('accFillSz'),average_price=r.get('avgPx'),fee=r.get('fee'),fee_currency=r.get('feeCcy'))
                        return r
            except Exception: pass
            time.sleep(.7)
        raise RuntimeError('ORDER_STATUS_UNKNOWN_CHECK_OKX_MANUALLY')
    def prepare(self,symbol):
        self.preflight()
        rows(self.ex.private_post_account_set_leverage({'instId':symbol,'lever':'1','mgnMode':'isolated'}))
        lev=rows(self.ex.private_get_account_leverage_info({'instId':symbol,'mgnMode':'isolated'}))
        if not lev or any(D(r['lever'])!=1 for r in lev): raise RuntimeError('LEVERAGE_NOT_1X')
    def open(self,symbol,inst,book):
        # Re-read top of book after account/leverage operations; no delayed archive signals.
        if time.time()-book.exchange_ts_ms/1000>2: return False
        data=rows(self.ex.public_get_market_books({'instId':symbol,'sz':'1'}))[0]
        if not -1<=time.time()-int(data['ts'])/1000<=2: return False
        px,depth=map(D,data['asks'][0][:2]); original=D(str(book.ask))
        if px>original or px<original*D('.999'): return False
        if time.time()-book.exchange_ts_ms/1000>2: return False
        face=D(str(inst.contract_value))*D(str(inst.contract_multiplier))
        qty=qty_for(face,px,inst.lot_size,inst.min_size,depth)
        if not qty: return False
        self.j.update(state='ENTRY_ATTEMPT',symbol=symbol,entry_limit=str(px),entry_notional_cap=str(qty*face*px)); save(self.j)
        r=self.order(symbol,'buy',qty,px)
        filled=D(r.get('accFillSz') or '0'); self.j['filled']=str(filled)
        self.j['state']='OPEN' if filled else 'NO_FILL'; save(self.j)
        return True
    def close(self):
        symbol=self.j['symbol']; expected=D(self.j['filled'])
        for _ in range(4):
            matches=[r for r in self.positions() if r['instId']==symbol]
            if not matches:
                self.j['state']='FLAT'; save(self.j); log('FLAT_CONFIRMED',symbol=symbol); return
            if len(matches)!=1: raise RuntimeError('UNEXPECTED_POSITION_CHECK_MANUALLY')
            p=matches[0]; q=D(p['pos'])
            if p.get('mgnMode')!='isolated' or p.get('posSide')!='net' or q<=0 or q>expected:
                raise RuntimeError('UNEXPECTED_POSITION_CHECK_MANUALLY')
            self.j['state']='EXIT_ATTEMPT'; save(self.j)
            r=self.order(symbol,'sell',q)
            expected-=D(r.get('accFillSz') or '0')
            time.sleep(1)
        if any(r['instId']==symbol for r in self.positions()): raise RuntimeError('POSITION_REMAINS_CLOSE_MANUALLY')
        self.j['state']='FLAT'; save(self.j); log('FLAT_CONFIRMED',symbol=symbol)
    def report(self):
        # Actual exchange-reported fee/fill information, not estimated profit.
        log('FINAL',state=self.j['state'],orders=self.j['orders'],funding_and_realized_pnl_not_reconciled=True)

async def run(broker):
    sys.path.insert(0,str(SRC)); sys.path.insert(0,str(RUN))
    import numpy as np
    from argon_live.market import MarketFeed,MarketState,load_instruments,Trade
    from argon_live.programs import parse_program
    state=json.loads(FROZEN.read_text()); source=(FROZEN.parent/'policy.py').read_bytes()
    if hashlib.sha256(source).hexdigest()!=state['policy_sha256']: raise RuntimeError('POLICY_HASH_MISMATCH')
    mod={}; exec(compile(source,str(FROZEN.parent/'policy.py'),'exec'),mod)
    spec=mod['SPEC']; programs=[parse_program(s) for s in spec['programs']]
    if spec['mode']!='COMBINED' or len(programs)!=5 or list(spec['columns'])!=list(range(15)): raise RuntimeError('FEATURE_CONTRACT_MISMATCH')
    if time.time()>=state['end']: raise RuntimeError('FROZEN_WINDOW_EXPIRED')
    settings=SimpleNamespace(okx_rest='https://www.okx.com',okx_ws='wss://ws.okx.com:8443/ws/v5/public',max_symbols=0,max_book_age_seconds=2.)
    inst=await asyncio.to_thread(load_instruments,settings)
    inst={s:i for s,i in inst.items() if i.contract_ccy==i.base_ccy and i.contract_multiplier==1}
    states={s:MarketState(i) for s,i in inst.items()}; last={}; sampled={}; count=0; dropped=0; prepared=set()
    q=asyncio.Queue(maxsize=50000); feed=MarketFeed(settings,inst,q)
    await feed.start(); start=time.monotonic(); report=start
    log('REAL_MODE_ARMED',max_entry_notional='0.50',leverage=1,side='LONG_ONLY',max_entry_attempts=1,hold_seconds=HOLD,history_qualified=True,forward_qualified=False)
    try:
        while time.monotonic()-start<1800 and time.time()<state['end']:
            if time.monotonic()-report>=15:
                log('HEARTBEAT',scored=count,markets=len(last),dropped_events=feed.dropped_events); report=time.monotonic()
            try: event=await asyncio.wait_for(q.get(),timeout=1)
            except asyncio.TimeoutError: continue
            b=event.value
            if isinstance(b,Trade): continue
            if feed.dropped_events!=dropped:
                dropped=feed.dropped_events; states={s:MarketState(i) for s,i in inst.items()}; last.clear()
            ts=b.exchange_ts_ms/1000; s=b.symbol
            if not -1<=time.time()-ts<=2 or ts<=last.get(s,0): continue
            if s in last and ts-last[s]>10: states[s]=MarketState(inst[s])
            last[s]=ts; x=states[s].features(b)
            if x[9]<100 or ts-sampled.get(s,0)<300: continue
            sampled[s]=ts; raw=x.reshape(1,10)
            features=np.column_stack([raw]+[p.evaluate(raw) for p in programs]); l,r=map(int,mod['predict'](features)[0]); count+=1
            if mod['decide'](l,r)!=1: continue
            log('LONG_SIGNAL',symbol=s,edge_bps=l/1000)
            if not qty_for(inst[s].contract_value,b.ask,inst[s].lot_size,inst[s].min_size,b.ask_size): continue
            if s not in prepared:
                broker.prepare(s); prepared.add(s); sampled.pop(s,None)
                log('LEVERAGE_VERIFIED_RECHECK_SIGNAL',symbol=s)
                continue
            # Synchronous order sequence: Ctrl+C leaves durable journal, no new entry.
            if not broker.open(s,inst[s],b): continue
            if broker.j['state']=='OPEN':
                try:
                    await feed.stop()
                    await asyncio.sleep(HOLD)
                finally: broker.close()
            broker.report(); return
        log('NO_REAL_ORDER',reason='NO_ELIGIBLE_FRESH_LONG_SIGNAL_OR_EXPIRED')
    finally: await feed.stop()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--real',action='store_true'); a=p.parse_args()
    if a.selftest:
        assert qty_for(1,1,.01,.01,10)==D('.49')
        assert qty_for(1,100,1,1,10)==0
        assert qty_for(1,1,.01,.01,.03)==D('.03')
        log('SELFTEST_OK',scope='quantity_arithmetic_only'); sys.exit(0)
    if not a.real: p.error('Explicit --real required')
    RUN.mkdir(exist_ok=True); lock=(RUN/'real.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if JOURNAL.exists(): raise SystemExit('Existing journal: review exchange positions/orders before another experiment. No automatic reset.')
    b=Broker()
    try:
        b.preflight(); asyncio.run(run(b))
    except KeyboardInterrupt:
        log('INTERRUPTED',journal=str(JOURNAL),check_exchange_manually=True)
    except Exception as e:
        log('HALTED',error_type=type(e).__name__,reason=str(e) if isinstance(e,RuntimeError) else 'See account/exchange status',journal=str(JOURNAL),check_exchange_manually=True); sys.exit(1)
