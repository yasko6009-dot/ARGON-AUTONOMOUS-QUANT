#!/usr/bin/env python3
"""Fresh public market signals + one-position micro paper replay. No private API or orders."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
import argparse, asyncio, hashlib, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path.home() / 'ARGON_OPEN_DEVELOPER' / 'DETERMINISTIC_V2_1'
SRC = Path.home() / 'ARGON_AUTONOMOUS_QUANT'
BUDGET = 0.50
HORIZON = 300
# Diagnostic assumptions; not actual exchange fees or realized fills.
FEE_BPS = 5.0
EXTRA_STRESS_BPS = 8.0

def log(event, **data):
    print(json.dumps(dict(event=event, **data, real_orders=0), allow_nan=False), flush=True)

def build_features(raw, programs, mode):
    raw = np.asarray(raw, dtype=float).reshape(1, 10)
    z = np.column_stack([p.evaluate(raw) for p in programs]) if programs else np.empty((1, 0))
    if mode == 'RAW': return raw
    if mode == 'DSL': return z
    if mode == 'COMBINED': return np.column_stack((raw, z))
    raise ValueError('UNKNOWN_FEATURE_MODE')

def choose_quantity(inst, book, side):
    px = book.ask if side == 1 else book.bid
    qty = inst.contracts_for_notional(BUDGET, px)
    depth = book.ask_size if side == 1 else book.bid_size
    if qty <= 0 or qty > depth or inst.notional(qty, px) > BUDGET + 1e-10:
        return 0., px
    return qty, px

def paper_return(inst, p, exit_px):
    entry_notional = inst.notional(p['qty'], p['entry'])
    exit_notional = inst.notional(p['qty'], exit_px)
    gross = inst.pnl(p['side'], p['qty'], p['entry'], exit_px)
    fees = (entry_notional + exit_notional) * FEE_BPS / 10000
    base = gross - fees
    stress = base - entry_notional * EXTRA_STRESS_BPS / 10000
    return base, stress, stress / entry_notional * 10000

def selftest():
    class FakeProgram:
        def evaluate(self, x): return x[:, 0] + x[:, 2]
    raw = np.arange(10.)
    np.testing.assert_array_equal(build_features(raw, [FakeProgram()], 'COMBINED'), np.array([[*raw, 2.]]))
    inst = SimpleNamespace(contracts_for_notional=lambda n,p: math.floor(n/p*100)/100,
        notional=lambda q,p:q*p, pnl=lambda s,q,a,b:s*q*(b-a))
    book = SimpleNamespace(ask=1.,bid=.99,ask_size=1.,bid_size=1.)
    q, px=choose_quantity(inst,book,1)
    assert q==.5 and px==1.
    base, stress, bps=paper_return(inst,dict(qty=q,entry=px,side=1),1.02)
    assert 0<stress<base and bps>0
    book.ask_size=.1
    assert choose_quantity(inst,book,1)[0]==0
    log('SELFTEST_OK')

async def run(args):
    sys.path.insert(0,str(SRC))
    from argon_live.market import MarketFeed, MarketState, load_instruments, Trade
    from argon_live.programs import parse_program
    frozen=ROOT/'runs'/'1797318061494522713'/'frozen.json'
    state=json.loads(frozen.read_text())
    policy=frozen.parent/'policy.py'
    source=policy.read_bytes()
    sha=hashlib.sha256(source).hexdigest()
    if sha != state['policy_sha256']: raise RuntimeError('POLICY_HASH_MISMATCH')
    mod={}; exec(compile(source,str(policy),'exec'),mod)
    spec=mod['SPEC']; programs=[parse_program(s) for s in spec['programs']]
    dimension=len(spec['model']['mu'])
    test=build_features(np.zeros(10),programs,spec['mode'])
    if test.shape != (1,dimension) or not np.array_equal(spec['columns'],np.arange(dimension)):
        raise RuntimeError('FEATURE_CONTRACT_MISMATCH')
    if mod['predict'](test).shape != (1,2): raise RuntimeError('PREDICT_CONTRACT_MISMATCH')
    # Only the fields used by the uploaded public feed. Separate runtime, no research engine.
    settings=SimpleNamespace(okx_rest=os.environ.get('ARGON_MICRO_REST','https://www.okx.com'),
        okx_ws=os.environ.get('ARGON_MICRO_WS','wss://ws.okx.com:8443/ws/v5/public'),
        max_symbols=0,max_book_age_seconds=2.0)
    if time.time()>=state['end']: raise RuntimeError('FROZEN_WINDOW_EXPIRED')
    instruments=await asyncio.to_thread(load_instruments,settings)
    states={s:MarketState(i) for s,i in instruments.items()}
    queue=asyncio.Queue(maxsize=50000); feed=MarketFeed(settings,instruments,queue)
    last={}; sampled={}; seen=set(); warm=set(); pos=None
    scored=signals=closed=0; net=0.; t0=time.monotonic(); report=t0; dropped=0
    log('START',markets=len(instruments),features=dimension,policy_sha256=sha,
        threshold_bps=mod['THRESHOLD']/1000,budget_usdt=BUDGET,sample_seconds=args.sample_seconds,
        paper_only=True,actual_live_fills=False,fees_bps_per_side=FEE_BPS,
        extra_stress_bps=EXTRA_STRESS_BPS,funding_included=False)
    await feed.start()
    try:
        while True:
            now=time.monotonic(); expired=time.time()>=state['end']
            ending=expired or (args.duration>0 and now-t0>=args.duration)
            if ending and pos is None: break
            if now-report>=15:
                log('HEARTBEAT',books_markets=len(seen),warm_markets=len(warm),scored=scored,
                    signals=signals,paper_closed=closed,paper_stress_usdt=net,
                    open_symbol=pos['symbol'] if pos else None,dropped_events=feed.dropped_events,
                    paper_only=True)
                report=now
            try: event=await asyncio.wait_for(queue.get(),timeout=1)
            except asyncio.TimeoutError: continue
            b=event.value
            if isinstance(b,Trade): continue  # Uploaded 10-feature vector does not depend on trades.
            if feed.dropped_events!=dropped:
                dropped=feed.dropped_events
                states={s:MarketState(i) for s,i in instruments.items()}; warm.clear(); last.clear()
                log('FEED_GAP_RESET',dropped_events=dropped)
            s=b.symbol; ts=b.exchange_ts_ms/1000
            if not -1<=time.time()-ts<=settings.max_book_age_seconds or ts<=last.get(s,0): continue
            if not (math.isfinite(b.bid) and math.isfinite(b.ask) and 0<b.bid<=b.ask): continue
            if s in last and ts-last[s]>10:
                states[s]=MarketState(instruments[s]); warm.discard(s)
            last[s]=ts; seen.add(s)
            x=states[s].features(b)
            if pos and pos['symbol']==s and ts>=pos['due']:
                px=b.bid if pos['side']==1 else b.ask
                depth=b.bid_size if pos['side']==1 else b.ask_size
                if depth>=pos['qty']:
                    base,stress,bps=paper_return(instruments[s],pos,px)
                    closed+=1; net+=stress
                    log('PAPER_CLOSE',symbol=s,exit_price=px,base_usdt=base,stress_usdt=stress,
                        stress_bps=bps,hold_seconds=ts-pos['ts'],funding_included=False)
                    pos=None
            if x[9]<100: continue
            warm.add(s)
            if ending or ts-sampled.get(s,0)<args.sample_seconds: continue
            sampled[s]=ts
            f=build_features(x,programs,spec['mode']); p=mod['predict'](f)[0]
            l,r=map(int,p); action=mod['decide'](l,r); scored+=1
            if not action: continue
            signals+=1
            qty,px=choose_quantity(instruments[s],b,action)
            log('SIGNAL',symbol=s,side='LONG' if action==1 else 'SHORT',long_bps=l/1000,
                short_bps=r/1000,book_age_seconds=round(time.time()-ts,3),spread_bps=b.spread_bps,
                fits_budget=qty>0,position_busy=pos is not None)
            if pos is None and qty>0:
                pos=dict(symbol=s,side=action,qty=qty,entry=px,ts=ts,due=ts+HORIZON)
                log('PAPER_OPEN',symbol=s,side='LONG' if action==1 else 'SHORT',contracts=qty,
                    entry_price=px,notional_usdt=instruments[s].notional(qty,px))
    finally:
        await feed.stop()
        log('STOP',scored=scored,signals=signals,paper_closed=closed,paper_stress_usdt=net,
            unclosed_paper_position=pos,paper_only=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true')
    p.add_argument('--duration',type=int,default=0); p.add_argument('--sample-seconds',type=int,default=300)
    a=p.parse_args()
    if a.duration<0 or a.sample_seconds<=0: p.error('Invalid duration or interval')
    if a.selftest: selftest()
    else:
        try: asyncio.run(run(a))
        except KeyboardInterrupt: pass
