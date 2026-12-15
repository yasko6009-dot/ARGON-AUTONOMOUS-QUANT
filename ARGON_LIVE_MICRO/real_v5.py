#!/usr/bin/env python3
"""V5 one-shot execution: training-aligned history, explicit data health, conservative reconciliation."""
import argparse, asyncio, hashlib, json, math, os, sys, time, uuid, fcntl
from decimal import Decimal, ROUND_DOWN
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT=Path.home()/"ARGON_OPEN_DEVELOPER"/"DETERMINISTIC_V2_1"
SRC=Path.home()/"ARGON_AUTONOMOUS_QUANT"
RUN=Path.home()/"ARGON_LIVE_MICRO"
FROZEN=ROOT/"runs"/"1797318061494522713"/"frozen.json"
CAP=Decimal('0.50'); TARGET=Decimal('0.49'); HOLD=300
JOURNAL=RUN/'REAL_ORDER_JOURNAL.json'
D=Decimal
RECHECK_SECONDS=1.0; RECHECK_WINDOW=30.0; PREP_TTL=120.0

def fresh(book,expiry):
    return (time.time()<expiry and -1<=time.time()-book.exchange_ts_ms/1000<=2
            and 0<=time.monotonic()-book.local_ts<=1)

def log(event, **kw):
    print(json.dumps(dict(event=event, **kw),default=str,allow_nan=False),flush=True)

def qty_for(face,price,lot,minimum,depth):
    face,price,lot,minimum,depth=map(lambda x:D(str(x)),(face,price,lot,minimum,depth))
    if min(face,price,lot,minimum,depth)<=0: return D(0)
    q=(min(TARGET/(face*price),depth)/lot).to_integral_value(rounding=ROUND_DOWN)*lot
    return q if q>=minimum and q*face*price<=CAP else D(0)

def direction(action):
    if action == 1: return 'LONG', 'buy', 'sell', 'asks'
    if action == -1: return 'SHORT', 'sell', 'buy', 'bids'
    raise ValueError('INVALID_ACTION')

def book_values(book,action):
    return (book.ask,book.ask_size) if action==1 else (book.bid,book.bid_size)

def sizing_price(px,ask,action):
    # Reserve room for price improvement on a sell order. This is a sizing
    # reference, not an exchange-enforced maximum fill price.
    return px if action==1 else max(px,ask)*D('1.02')

def save(j):
    temp=JOURNAL.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(j,f,default=str,indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(temp,JOURNAL)
    fd=os.open(str(JOURNAL.parent),os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def rows(result):
    if str(result.get('code'))!='0': raise RuntimeError('OKX_REQUEST_FAILED')
    return result['data']

class EntryNotSent(RuntimeError):
    """Entry expired locally before any order request was sent."""

class HistoryTracker:
    """Use the research MarketState without inventing samples across quiet periods.
    A sparse books5 stream is not itself evidence of lost data. Only known
    queue loss discards histories. Exchange and local freshness are separate.
    """
    def __init__(self, instruments, factory):
        self.instruments=instruments; self.factory=factory
        self.states={}; self.last={}; self.warm=set(); self.sparse=set()
        self.reset()
    def reset(self):
        self.states={s:self.factory(i) for s,i in self.instruments.items()}
        self.last.clear(); self.warm.clear(); self.sparse.clear()
    def update(self,book,counts,expiry):
        s=book.symbol; ts=book.exchange_ts_ms/1000
        if s not in self.states:
            counts['UNKNOWN_SYMBOL']+=1; return None
        wall=time.time()
        if wall>=expiry or not -1<=wall-ts<=2:
            counts['STALE_EXCHANGE_BOOK']+=1; return None
        if ts<=self.last.get(s,0):
            counts['DUPLICATE_OR_OUT_OF_ORDER']+=1; return None
        if not (all(math.isfinite(v) for v in (book.bid,book.ask,book.bid_size,book.ask_size)) and 0<book.bid<=book.ask and min(book.bid_size,book.ask_size)>0):
            counts['INVALID_BOOK']+=1; return None
        if s in self.last and ts-self.last[s]>10:
            counts['SPARSE_INTERVAL_PRESERVED']+=1; self.sparse.add(s)
        self.last[s]=ts
        x=self.states[s].features(book)
        if x[9]<100:
            counts['WARMUP_BOOK']+=1; return None
        self.warm.add(s)
        if not fresh(book,expiry):
            counts['STALE_LOCAL_FOR_ENTRY']+=1; return None
        return x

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
    def order(self,symbol,side,qty,px=None,entry_guard=None):
        cid='arg'+uuid.uuid4().hex[:28]
        req={'instId':symbol,'tdMode':'isolated','posSide':'net','side':side,'ordType':'ioc' if px is not None else 'market','sz':format(qty,'f'),'clOrdId':cid}
        if px is not None: req['px']=format(px,'f')
        else: req['reduceOnly']=True
        record={'request':req,'state':'SUBMIT_UNKNOWN'}; self.j['orders'].append(record); save(self.j)
        if entry_guard is not None and not entry_guard():
            record['state']='NOT_SENT'; self.j['state']='ABORTED_BEFORE_SUBMIT'; save(self.j)
            raise EntryNotSent('STALE_AFTER_ORDER_JOURNAL')
        log('SUBMIT_REAL_ORDER',symbol=symbol,side=side,contracts=qty,client_id=cid)
        t=time.monotonic()
        if px is not None: self.entry_send_monotonic=t
        try:
            ack=rows(self.ex.private_post_trade_order(req))[0]
            record['ack']=ack; save(self.j)
            log('ORDER_ACK',client_id=cid,elapsed_ms=round((time.monotonic()-t)*1000,1),s_code=ack.get('sCode'))
        except Exception as e:
            log('ORDER_ACK_UNCERTAIN',error_type=type(e).__name__,client_id=cid)
        # Never resubmit on ambiguous acknowledgement. Look up the unique client ID.
        # If the API returns a per-order failure, still reconcile by client ID.
        # Transport/CCXT exceptions may be ambiguous; never send a second entry.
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
        req={'instId':symbol,'mgnMode':'isolated'}
        lev=rows(self.ex.private_get_account_leverage_info(req))
        if not lev or any(D(r['lever'])!=1 for r in lev):
            rows(self.ex.private_post_account_set_leverage({**req,'lever':'1'}))
            lev=rows(self.ex.private_get_account_leverage_info(req))
        if not lev or any(D(r['lever'])!=1 for r in lev): raise RuntimeError('LEVERAGE_NOT_1X')
    def open(self,symbol,inst,book,action,expiry):
        label,entry,_,level=direction(action)
        # The caller recomputes the original model on this exact fresh WS book.
        # IOC limit prevents a worse fill price than the freshly scored bid/ask.
        if not fresh(book,expiry):
            log('ENTRY_SKIPPED',symbol=symbol,reason='STALE_SIGNAL_OR_EXPIRED'); return False
        px,depth=map(lambda v:D(str(v)),book_values(book,action))
        ask=D(str(book.ask)); bid=D(str(book.bid))
        if not all(v.is_finite() for v in (px,depth,ask,bid)) or min(px,depth,ask,bid)<=0 or bid>ask:
            log('ENTRY_SKIPPED',symbol=symbol,reason='INVALID_BOOK'); return False
        face=D(str(inst.contract_value))*D(str(inst.contract_multiplier))
        reference=sizing_price(px,ask,action)
        qty=qty_for(face,reference,inst.lot_size,inst.min_size,depth)
        if not qty:
            log('ENTRY_SKIPPED',symbol=symbol,reason='MIN_SIZE_OR_DEPTH'); return False
        if not fresh(book,expiry):
            log('ENTRY_SKIPPED',symbol=symbol,reason='STALE_AFTER_SIZING'); return False
        log('ENTRY_FRESH_BOOK',symbol=symbol,direction=label,price=px,contracts=qty,book_age_ms=round((time.time()-book.exchange_ts_ms/1000)*1000,1),local_age_ms=round((time.monotonic()-book.local_ts)*1000,1))
        self.j.update(state='ENTRY_ATTEMPT',symbol=symbol,direction=label,action=action,entry_limit=str(px),reference_notional=str(qty*face*reference)); save(self.j)
        if not fresh(book,expiry):
            self.j['state']='ABORTED_BEFORE_SUBMIT'; save(self.j)
            log('ENTRY_SKIPPED',symbol=symbol,reason='STALE_AFTER_JOURNAL'); return True
        try:
            r=self.order(symbol,entry,qty,px,entry_guard=lambda:fresh(book,expiry))
        except EntryNotSent:
            log('ENTRY_SKIPPED',symbol=symbol,reason='STALE_AFTER_ORDER_JOURNAL'); return True
        filled=D(r.get('accFillSz') or '0'); self.j['filled']=str(filled)
        if not filled.is_finite() or filled<0: raise RuntimeError('INVALID_ENTRY_FILL_CHECK_MANUALLY')
        self.j['state']='OPEN' if filled else 'NO_FILL'; save(self.j)
        if filled:
            # If the sell receives a much higher fill price, the actual
            # notional can exceed its pretrade estimate. Close immediately.
            try: actual=filled*face*D(r.get('avgPx') or '0')
            except Exception: actual=D(0)
            self.j['actual_entry_notional']=str(actual)
            self.j['close_immediately']=not actual.is_finite() or actual<=0 or actual>CAP or filled>qty
            save(self.j)
            log('ENTRY_FILLED',symbol=symbol,direction=label,actual_entry_notional=actual,close_immediately=self.j['close_immediately'])
        else:
            if any(p['instId']==symbol for p in self.positions()): raise RuntimeError('NO_FILL_BUT_POSITION_PRESENT_CHECK_MANUALLY')
            log('ENTRY_NO_FILL',symbol=symbol)
        return True
    def observed_position(self):
        symbol=self.j['symbol']; action=self.j['action']; expected=D(self.j['filled'])
        positions=self.positions()
        if any(p['instId']!=symbol for p in positions): raise RuntimeError('UNEXPECTED_OTHER_POSITION_CHECK_MANUALLY')
        if not positions: return D(0)
        if len(positions)!=1: raise RuntimeError('UNEXPECTED_POSITION_CHECK_MANUALLY')
        p=positions[0]; signed=D(p['pos']); q=abs(signed)
        if not q.is_finite() or p.get('mgnMode')!='isolated' or p.get('posSide')!='net' or signed*action<=0 or q>expected:
            raise RuntimeError('UNEXPECTED_POSITION_CHECK_MANUALLY')
        return q
    def confirm_entry_position(self):
        expected=D(self.j['filled'])
        for _ in range(5):
            if self.observed_position()==expected:
                self.j['entry_position_verified']=True; save(self.j)
                log('ENTRY_POSITION_VERIFIED',symbol=self.j['symbol'],contracts=expected)
                return True
            time.sleep(.5)
        log('ENTRY_POSITION_NOT_VERIFIED',symbol=self.j['symbol'])
        return False
    def close(self):
        symbol=self.j['symbol']; expected=D(self.j['filled']); action=self.j['action']
        _,_,exit_side,_=direction(action)
        # A successful order lookup can precede the positions endpoint update.
        # Never claim flat solely on one empty read; for an unverified entry,
        # also require evidence of an actual closing fill.
        exit_filled=D(0); zero_reads=0; sent=0; remaining=expected
        for _ in range(14):
            q=self.observed_position()
            if not q:
                zero_reads+=1
                if zero_reads>=3 and (self.j.get('entry_position_verified') or exit_filled>=expected):
                    self.j['state']='FLAT'; save(self.j); log('FLAT_CONFIRMED',symbol=symbol); return
                time.sleep(.5); continue
            zero_reads=0
            if q>remaining:
                # Position endpoint may still show pre-close size; do not duplicate.
                time.sleep(.5); continue
            if sent>=4: break
            self.j['state']='EXIT_ATTEMPT'; save(self.j)
            r=self.order(symbol,exit_side,q); sent+=1
            filled=D(r.get('accFillSz') or '0')
            if not filled.is_finite() or filled<0 or filled>q: raise RuntimeError('INVALID_EXIT_FILL_CHECK_MANUALLY')
            exit_filled+=filled; remaining-=filled
            time.sleep(.7)
        raise RuntimeError('FLAT_NOT_VERIFIED_CHECK_OKX_MANUALLY')
    def report(self):
        # Actual exchange-reported fee/fill information, not estimated profit.
        log('FINAL',state=self.j['state'],orders=self.j['orders'],funding_and_realized_pnl_not_reconciled=True)

class Rechecks:
    def __init__(self): self.windows={}
    def start(self,symbol,now,reason):
        self.windows[symbol]=(now+RECHECK_WINDOW,now,reason)
        log('RECHECK_WINDOW_STARTED',symbol=symbol,reason=reason,window_seconds=RECHECK_WINDOW)
    def expire(self,now):
        for s,(end,_,reason) in list(self.windows.items()):
            if now>=end:
                del self.windows[s]
                log('RECHECK_WINDOW_EXPIRED',symbol=s,reason=reason)
    def eligible(self,symbol,now,book_local,ready_after):
        if symbol not in self.windows: return None
        end,next_at,reason=self.windows[symbol]
        if now>=end:
            del self.windows[symbol]; log('RECHECK_WINDOW_EXPIRED',symbol=symbol,reason=reason); return None
        if now<next_at or book_local<ready_after: return False
        self.windows[symbol]=(end,now+RECHECK_SECONDS,reason)
        return True
    def clear(self): self.windows.clear()

async def run(broker,scan_seconds):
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
    history=HistoryTracker(inst,MarketState); sampled={}; count=0; dropped=0; prepared={}; counts=Counter(); max_l=None; max_r=None; prep_task=None; prep_symbol=None; recheck=Rechecks(); ready_after={}
    q=asyncio.Queue(maxsize=50000); feed=MarketFeed(settings,inst,q)
    await feed.start(); start=time.monotonic(); report=start
    log('REAL_MODE_ARMED',reference_entry_cap='0.50',leverage=1,side='LONG_SHORT',max_entry_attempts=1,hold_seconds=HOLD,scan_seconds=scan_seconds,frozen_end=state['end'],policy_sha256=state['policy_sha256'],threshold_bps=mod['THRESHOLD']/1000,forward_qualified=False,execution_version=5,history_policy='RESEARCH_MATCH_SPARSE_PRESERVED',entry_price_source='FRESH_SCORED_WS_IOC',recheck_seconds=RECHECK_SECONDS,recheck_window=RECHECK_WINDOW)
    try:
        while time.monotonic()-start<scan_seconds and time.time()<state['end']:
            recheck.expire(time.monotonic())
            if prep_task is not None and prep_task.done():
                elapsed=prep_task.result()
                prepared[prep_symbol]=time.monotonic(); ready_after[prep_symbol]=time.monotonic()
                recheck.start(prep_symbol,time.monotonic(),'PREPARED')
                log('LEVERAGE_VERIFIED_RECHECK_SIGNAL',symbol=prep_symbol,prepare_ms=round(elapsed*1000,1))
                prep_task=None; prep_symbol=None
            if time.monotonic()-report>=15:
                log('HEARTBEAT',scored=count,markets=len(history.last),warm_markets=len(history.warm),sparse_markets=len(history.sparse),subscribed_markets=len(inst),dropped_events=feed.dropped_events,decisions=dict(counts),max_long_bps=max_l,max_short_bps=max_r,active_rechecks=len(recheck.windows),queue_size=q.qsize(),prepared_markets=len(prepared)); report=time.monotonic()
            try: event=await asyncio.wait_for(q.get(),timeout=1)
            except asyncio.TimeoutError: continue
            b=event.value
            if feed.dropped_events!=dropped:
                dropped=feed.dropped_events; history.reset(); recheck.clear(); sampled.clear()
                counts['CONFIRMED_QUEUE_LOSS_RESET']+=1
                log('DATA_GAP_RESET',dropped_events=dropped)
            if isinstance(b,Trade): continue
            ts=b.exchange_ts_ms/1000; s=b.symbol
            x=history.update(b,counts,state['end'])
            if x is None: continue
            now=time.monotonic()
            retry=recheck.eligible(s,now,b.local_ts,ready_after.get(s,0))
            if retry is False: continue
            if retry is None and ts-sampled.get(s,0)<300: continue
            sampled[s]=ts; raw=x.reshape(1,10)
            features=np.column_stack([raw]+[p.evaluate(raw) for p in programs]); l,r=map(int,mod['predict'](features)[0]); count+=1
            action=mod['decide'](l,r)
            max_l=l/1000 if max_l is None else max(max_l,l/1000)
            max_r=r/1000 if max_r is None else max(max_r,r/1000)
            if not action:
                counts['HOLD']+=1
                if retry:
                    counts['RECHECK_HOLD']+=1
                    log('RECHECK_HOLD',symbol=s,long_bps=l/1000,short_bps=r/1000)
                continue
            label,_,_,_=direction(action); counts[label]+=1
            px,depth=book_values(b,action)
            ref=sizing_price(D(str(px)),D(str(b.ask)),action)
            qty=qty_for(inst[s].contract_value,ref,inst[s].lot_size,inst[s].min_size,depth)
            log(label+'_SIGNAL',symbol=s,long_bps=l/1000,short_bps=r/1000,fits_budget=bool(qty),book_age_seconds=round(time.time()-ts,3))
            if not qty:
                counts['SIZE_REJECT']+=1
                log('SIGNAL_SIZE_REJECT',symbol=s,reason='MIN_SIZE_OR_DEPTH')
                continue
            if prep_task is not None:
                counts['PREPARATION_BUSY']+=1
                if s not in recheck.windows: recheck.start(s,now,'PREPARATION_BUSY')
                continue
            if s not in prepared or now-prepared[s]>PREP_TTL:
                prep_symbol=s
                async def prepare_async(symbol):
                    t=time.monotonic()
                    await asyncio.to_thread(broker.prepare,symbol)
                    return time.monotonic()-t
                prep_task=asyncio.create_task(prepare_async(s))
                log('PREPARATION_STARTED',symbol=s)
                continue
            expiry=min(state['end'],time.time()+max(0,scan_seconds-(time.monotonic()-start)))
            if not broker.open(s,inst[s],b,action,expiry):
                counts['ENTRY_RECHECK_REJECT']+=1
                if s not in recheck.windows: recheck.start(s,time.monotonic(),'ENTRY_REJECT')
                continue
            if broker.j['state']=='OPEN':
                try:
                    # Bound holding time from submission, including delayed acknowledgement.
                    opened_at=broker.entry_send_monotonic
                    await feed.stop()
                    verified=broker.confirm_entry_position()
                    await asyncio.sleep(0 if broker.j.get('close_immediately') or not verified else max(0,HOLD-(time.monotonic()-opened_at)))
                finally:
                    # Synchronous cleanup avoids abandoning a background exit thread on Ctrl+C.
                    broker.close()
            broker.report(); return
        log('NO_REAL_ORDER',reason='NO_ELIGIBLE_FRESH_SIGNAL_OR_EXPIRED',scored=count,decisions=dict(counts),max_long_bps=max_l,max_short_bps=max_r)
    finally:
        try:
            if prep_task is not None: await asyncio.shield(prep_task)
        finally: await feed.stop()

def selftest():
    import tempfile
    from unittest.mock import patch
    global JOURNAL
    old=JOURNAL
    try:
        with tempfile.TemporaryDirectory() as td:
            JOURNAL=Path(td)/'test.json'
            for action in (1,-1):
                label,entry,exit_side,_=direction(action)
                class FakeExchange:
                    def __init__(self): self.reqs=[]; self.pos=D(0); self.orders={}
                    def public_get_market_books(self,req):
                        raise AssertionError('V3 must not refetch REST book before submission')
                    def private_post_trade_order(self,req):
                        self.reqs.append(req.copy()); qty=D(req['sz'])
                        self.pos+=qty if req['side']=='buy' else -qty
                        self.orders[req['clOrdId']]={'state':'filled','accFillSz':req['sz'],'avgPx':req.get('px','1'),'fee':'0','feeCcy':'USDT'}
                        return {'code':'0','data':[{'sCode':'0'}]}
                    def private_get_trade_order(self,req): return {'code':'0','data':[self.orders[req['clOrdId']]]}
                    def private_get_account_positions(self,req):
                        return {'code':'0','data':[{'instId':'TEST-USDT-SWAP','pos':str(self.pos),'posSide':'net','mgnMode':'isolated'}] if self.pos else []}
                broker=Broker.__new__(Broker); broker.ex=FakeExchange(); broker.j={'state':'PREFLIGHT','orders':[]}
                instrument=SimpleNamespace(contract_value=1,contract_multiplier=1,lot_size=.01,min_size=.01)
                book=SimpleNamespace(ask=1.,bid=.99,ask_size=10.,bid_size=10.,exchange_ts_ms=int(time.time()*1000),local_ts=time.monotonic())
                with patch(__name__+'.log'),patch(__name__+'.time.sleep'):
                    stale=SimpleNamespace(**vars(book)); stale.exchange_ts_ms-=3000
                    assert not broker.open('TEST-USDT-SWAP',instrument,stale,action,time.time()+10)
                    assert not broker.ex.reqs
                    assert not broker.open('TEST-USDT-SWAP',instrument,book,action,time.time()-1)
                    assert not broker.ex.reqs
                    stale_local=SimpleNamespace(**vars(book)); stale_local.local_ts-=2
                    assert not broker.open('TEST-USDT-SWAP',instrument,stale_local,action,time.time()+10)
                    assert not broker.ex.reqs
                    # A freshly rescored changed bid/ask is used as the IOC limit.
                    book.bid=.98; book.ask=.985
                    assert broker.open('TEST-USDT-SWAP',instrument,book,action,time.time()+10)
                    assert broker.j['state']=='OPEN' and broker.j['action']==action
                    assert broker.ex.pos*action>0 and D(broker.j['actual_entry_notional'])<=CAP
                    assert broker.confirm_entry_position()
                    broker.close()
                a,b=broker.ex.reqs
                assert D(a['px'])==D(str(book_values(book,action)[0]))
                assert a['side']==entry and a['ordType']=='ioc' and not a.get('reduceOnly',False)
                assert b['side']==exit_side and b['ordType']=='market' and b['reduceOnly'] is True
                assert broker.ex.pos==0 and broker.j['state']=='FLAT'
            # Staleness after the final order journal must not send any API request.
            broker=Broker.__new__(Broker); broker.ex=FakeExchange(); broker.j={'state':'PREFLIGHT','orders':[]}
            with patch(__name__+'.log'):
                try: broker.order('TEST-USDT-SWAP','buy',D('.1'),D('1'),entry_guard=lambda:False)
                except EntryNotSent: pass
                else: raise AssertionError('expired order was not blocked')
            assert not broker.ex.reqs and broker.j['state']=='ABORTED_BEFORE_SUBMIT'
            assert broker.j['orders'][0]['state']=='NOT_SENT'
            # Lost acknowledgement with a partially filled IOC: query the same ID, never resend entry.
            class PartialExchange:
                def __init__(self): self.requests=[]; self.orders={}; self.pos=D(0); self.lag=0
                def private_post_trade_order(self,req):
                    self.requests.append(req.copy()); q=D(req['sz'])
                    filled=q/2 if req['ordType']=='ioc' else q
                    self.pos+=filled if req['side']=='buy' else -filled
                    self.orders[req['clOrdId']]={'state':'canceled' if req['ordType']=='ioc' else 'filled','accFillSz':str(filled),'avgPx':req.get('px','1')}
                    if req['ordType']=='ioc':
                        self.lag=2
                        raise TimeoutError('mock lost acknowledgement')
                    return {'code':'0','data':[{'sCode':'0'}]}
                def private_get_trade_order(self,req):
                    return {'code':'0','data':[self.orders[req['clOrdId']]]}
                def private_get_account_positions(self,req):
                    if self.lag: self.lag-=1; return {'code':'0','data':[]}
                    return {'code':'0','data':[{'instId':'TEST-USDT-SWAP','pos':str(self.pos),'posSide':'net','mgnMode':'isolated'}] if self.pos else []}
            with patch(__name__+'.log'),patch(__name__+'.time.sleep'):
                broker=Broker.__new__(Broker); broker.ex=PartialExchange(); broker.j={'state':'PREFLIGHT','orders':[]}
                instrument=SimpleNamespace(contract_value=1,contract_multiplier=1,lot_size=.01,min_size=.01)
                book=SimpleNamespace(ask=1.,bid=.99,ask_size=10.,bid_size=10.,exchange_ts_ms=int(time.time()*1000),local_ts=time.monotonic())
                assert broker.open('TEST-USDT-SWAP',instrument,book,1,time.time()+10)
                assert len(broker.ex.requests)==1 and D(broker.j['filled'])==D('.245')
                assert broker.confirm_entry_position()
                broker.close(); assert broker.j['state']=='FLAT' and broker.ex.pos==0
                assert len(broker.ex.requests)==2 and D(broker.ex.requests[1]['sz'])==D('.245')
                # Unknown entry must not be falsely reported as flat.
                broker.j.update(state='OPEN',entry_position_verified=False); broker.ex.pos=D(0)
                try: broker.close()
                except RuntimeError as exc: assert 'FLAT_NOT_VERIFIED' in str(exc)
                else: raise AssertionError('false flat confirmation')
            with patch(__name__+'.log'):
                rc=Rechecks(); rc.start('EDEN',100,'PREPARED')
                assert rc.eligible('EDEN',100,99,100) is False
                assert rc.eligible('EDEN',100,100,100) is True
                # First HOLD leaves the window active; next valid tick remains eligible.
                assert 'EDEN' in rc.windows
                assert rc.eligible('EDEN',100.5,100.5,100) is False
                assert rc.eligible('EDEN',101,101,100) is True
                assert rc.eligible('EDEN',129.9,129.9,100) is True
                rc.expire(130); assert 'EDEN' not in rc.windows
                assert rc.eligible('EDEN',131,131,100) is None
                rc.start('EDEN',132,'PREPARATION_BUSY'); rc.clear(); assert not rc.windows
    finally: JOURNAL=old

def history_selftest():
    from unittest.mock import patch
    import numpy as np
    sys.path.insert(0,str(SRC))
    from argon_live.market import Book, Instrument, MarketState
    symbol='TEST-USDT-SWAP'
    inst=Instrument(symbol,'TEST','USDT','TEST',1.,1.,.01,.01)
    tracker=HistoryTracker({symbol:inst},MarketState)
    research=MarketState(inst); counts=Counter()
    wall=1800000000.; mono=1000.; expiry=wall+10000
    # 25 real samples, 11 s apart. V4 never reached coverage on this stream.
    for k in range(25):
        t=wall+k*11; m=mono+k*11; price=1+k*.001
        book=Book(symbol,int(t*1000),((price,10.),),((price+.001,12.),),m)
        expected=research.features(book)
        with patch(__name__+'.time.time',return_value=t+.05),patch(__name__+'.time.monotonic',return_value=m+.05):
            result=tracker.update(book,counts,expiry)
            if k<24: assert result is None
            else: np.testing.assert_array_equal(result,expected)
            assert tracker.update(book,counts,expiry) is None
    assert len(tracker.states[symbol].history)==25 and symbol in tracker.warm
    assert counts['SPARSE_INTERVAL_PRESERVED']==24
    assert counts['DUPLICATE_OR_OUT_OF_ORDER']==25
    # Late local delivery can populate the research history but cannot trade.
    t+=11; m+=11
    book=Book(symbol,int(t*1000),((1.,10.),),((1.001,12.),),m-1.5)
    with patch(__name__+'.time.time',return_value=t+.05),patch(__name__+'.time.monotonic',return_value=m):
        assert tracker.update(book,counts,expiry) is None
        assert counts['STALE_LOCAL_FOR_ENTRY']==1
    # Exchange-stale packet does not populate history at all.
    t+=11; m+=11
    book=Book(symbol,int((t-3)*1000),((1.,10.),),((1.001,12.),),m)
    with patch(__name__+'.time.time',return_value=t),patch(__name__+'.time.monotonic',return_value=m):
        assert tracker.update(book,counts,expiry) is None
        assert counts['STALE_EXCHANGE_BOOK']==1
    assert len(tracker.states[symbol].history)==26
    tracker.reset()
    assert not tracker.warm and not tracker.last and not tracker.states[symbol].history
    log('HISTORY_SELFTEST_OK',sparse_samples=25,research_features_equal=True,stale_entry_rejected=True,known_loss_reset=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--real',action='store_true'); p.add_argument('--scan-seconds',type=int,default=3600); a=p.parse_args()
    if not 1<=a.scan_seconds<=21600: p.error('scan-seconds must be between 1 and 21600')
    if a.selftest:
        assert qty_for(1,1,.01,.01,10)==D('.49')
        assert qty_for(1,100,1,1,10)==0
        assert qty_for(1,1,.01,.01,.03)==D('.03')
        selftest(); history_selftest(); log('SELFTEST_OK',scope='quantity_mock_long_short_open_close_stale_expired_fresh_ioc_persistent_recheck_position_verification_partial_ioc_lost_ack_research_history_parity'); sys.exit(0)
    if not a.real: p.error('Explicit --real required')
    RUN.mkdir(exist_ok=True); lock=(RUN/'real.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if JOURNAL.exists(): raise SystemExit('Existing journal: review exchange positions/orders before another experiment. No automatic reset.')
    b=Broker()
    try:
        b.preflight(); asyncio.run(run(b,a.scan_seconds))
    except KeyboardInterrupt:
        log('INTERRUPTED',journal=str(JOURNAL),check_exchange_manually=True)
    except Exception as e:
        log('HALTED',error_type=type(e).__name__,reason=str(e) if isinstance(e,RuntimeError) else 'See account/exchange status',journal=str(JOURNAL),check_exchange_manually=True); sys.exit(1)
