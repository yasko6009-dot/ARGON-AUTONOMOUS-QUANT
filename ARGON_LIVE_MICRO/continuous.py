#!/usr/bin/env python3
"""Serial supervisor for unchanged ARGON LIVE MICRO REAL V5. No auto model promotion."""
import argparse
import asyncio
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid
from decimal import Decimal

RUN = Path.home() / 'ARGON_LIVE_MICRO'
EXPECTED = '10072e220050b63b786e1c1418a8d3b3a9868158f3d437a51068df03fb41b652'


def emit(event, **fields):
    print(json.dumps({'event': event, **fields}, default=str), flush=True)


def load_v5():
    path = RUN / 'real_v5.py'
    spec = importlib.util.spec_from_file_location('argon_real_v5_original', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def approved_expiry(v5):
    frozen = json.loads(v5.FROZEN.read_text())
    digest = hashlib.sha256((v5.FROZEN.parent / 'policy.py').read_bytes()).hexdigest()
    if digest != EXPECTED or frozen['policy_sha256'] != EXPECTED:
        raise RuntimeError('APPROVED_POLICY_CHANGED')
    end = float(frozen['end'])
    if not 0 < end < float('inf'):
        raise RuntimeError('INVALID_EXPIRY')
    return end


def validated_journal(path):
    """Accept only known terminal V5 records with matching entry/exit fills."""
    j = json.loads(path.read_text())
    state = j['state']
    orders = j['orders']
    if state not in ('FLAT', 'NO_FILL', 'ABORTED_BEFORE_SUBMIT'):
        raise RuntimeError('UNRESOLVED_JOURNAL_' + str(state))
    if not isinstance(orders, list):
        raise RuntimeError('INVALID_JOURNAL_ORDERS')
    if state == 'ABORTED_BEFORE_SUBMIT':
        if len(orders)>1 or any(o.get('state')!='NOT_SENT' for o in orders):
            raise RuntimeError('UNRESOLVED_ABORT')
        return j
    if not orders or any(o.get('state')!='TERMINAL' for o in orders):
        raise RuntimeError('NON_TERMINAL_ORDERS')
    entry = orders[0]
    expected = Decimal(j['filled'])
    if not expected.is_finite() or expected < 0:
        raise RuntimeError('INVALID_FILL')
    def fill(o):
        r = o['exchange_order']
        if r['state'] not in ('filled','canceled','mmp_canceled'):
            raise RuntimeError('NON_TERMINAL_EXCHANGE_ORDER')
        x=Decimal(r['accFillSz'])
        if not x.is_finite() or x<0:
            raise RuntimeError('INVALID_ORDER_FILL')
        return x
    if entry['request']['ordType']!='ioc' or entry['request'].get('reduceOnly') or fill(entry)!=expected:
        raise RuntimeError('ENTRY_MISMATCH')
    symbol=entry['request']['instId']
    side=entry['request']['side']
    if symbol!=j['symbol'] or side not in ('buy','sell') or j['action']!=(1 if side=='buy' else -1):
        raise RuntimeError('ENTRY_DIRECTION_MISMATCH')
    if state=='NO_FILL':
        if expected!=0 or len(orders)!=1:
            raise RuntimeError('NO_FILL_MISMATCH')
        return j
    exits=orders[1:]
    if expected<=0 or not exits or not all(o['request'].get('reduceOnly') is True and o['request']['instId']==symbol and o['request']['side']==('sell' if side=='buy' else 'buy') for o in exits):
        raise RuntimeError('EXIT_MISMATCH')
    if sum((fill(o) for o in exits),Decimal(0))!=expected:
        raise RuntimeError('EXIT_FILL_MISMATCH')
    return j


def settle(v5, broker, archive):
    # No journal reset unless exchange verifies no positions/pending orders and
    # the previous journal is terminal. Archive by same-filesystem atomic rename.
    if not v5.JOURNAL.exists():
        broker.preflight()
        return None
    j=validated_journal(v5.JOURNAL)
    broker.preflight()
    archive.mkdir(mode=0o700, exist_ok=True)
    dest=archive / f'{time.time_ns()}_{uuid.uuid4().hex}_{j["state"]}.json'
    os.rename(v5.JOURNAL,dest)
    for d in (archive,v5.JOURNAL.parent):
        fd=os.open(str(d),os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    emit('JOURNAL_ARCHIVED',state=j['state'],path=str(dest))
    return j


def continuous(v5, expiry):
    archive=RUN/'continuous_journals'
    cycles=0
    completed=0
    # Existing V5 journal from the first completed real trade is checked too.
    while time.time()<expiry:
        if (RUN/'STOP_CONTINUOUS').exists():
            emit('STOP_REQUESTED_FLAT'); return
        broker=v5.Broker()
        settle(v5,broker,archive)
        # Reserve a complete nominal hold before the frozen validation ends.
        seconds=min(3600,int(expiry-time.time()-v5.HOLD))
        if seconds<1: break
        cycles+=1
        emit('CONTINUOUS_CYCLE',cycle=cycles,completed_in_session=completed,scan_seconds=seconds,policy_expiry=expiry)
        # This is the exact original V5 trading function; no overlapping runs.
        asyncio.run(v5.run(broker,seconds))
        if v5.JOURNAL.exists():
            j=settle(v5,broker,archive)
            if j['state']=='FLAT': completed+=1
        else:
            # No orders sent: still verify the account before another cycle.
            broker.preflight()
        emit('CYCLE_COMPLETE',cycle=cycles,completed_in_session=completed)
        # Brief pause only between completed cycles, never while a position is open.
        time.sleep(2)
        if approved_expiry(v5)!=expiry:
            raise RuntimeError('FROZEN_EXPIRY_CHANGED')
    emit('MODEL_WINDOW_ENDED_NO_NEW_ORDERS',completed_in_session=completed,policy_expiry=expiry)


def selftest():
    global RUN
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'journal.json'; a=Path(td)/'archive'
        v=SimpleNamespace(JOURNAL=p)
        b=Mock()
        def order(side, kind, amount, reduce=False):
            return {'request':{'side':side,'ordType':kind,'instId':'TEST','reduceOnly':reduce},'state':'TERMINAL','exchange_order':{'state':'filled','accFillSz':amount}}
        good={'state':'FLAT','symbol':'TEST','action':-1,'filled':'7','orders':[order('sell','ioc','7'),order('buy','market','3',True),order('buy','market','4',True)]}
        p.write_text(json.dumps(good))
        with patch(__name__+'.emit'):
            assert settle(v,b,a)['state']=='FLAT'
        assert not p.exists() and len(list(a.iterdir()))==1
        for bad in [dict(good,state='OPEN'),dict(good,orders=good['orders'][:2]),dict(good,orders=[dict(good['orders'][0],state='SUBMIT_UNKNOWN')]+good['orders'][1:])]:
            p.write_text(json.dumps(bad))
            try: settle(v,b,a)
            except RuntimeError: pass
            else: raise AssertionError('unsafe journal accepted')
            assert p.exists()
        p.write_text(json.dumps(good)); b.preflight.side_effect=RuntimeError('EXISTING_POSITION')
        try: settle(v,b,a)
        except RuntimeError: pass
        else: raise AssertionError('unsafe account accepted')
        assert p.exists()
        b.preflight.side_effect=None
        p.write_text(json.dumps({'state':'ABORTED_BEFORE_SUBMIT','orders':[]}));
        with patch(__name__+'.emit'): assert settle(v,b,a)['state']=='ABORTED_BEFORE_SUBMIT'
        nf=dict(good,state='NO_FILL',filled='0',orders=[order('sell','ioc','0')]); p.write_text(json.dumps(nf))
        with patch(__name__+'.emit'): assert settle(v,b,a)['state']=='NO_FILL'
    # Exercise actual supervisor loop with two sequential fake cycles.
    old_run=RUN
    try:
        with tempfile.TemporaryDirectory() as td:
            RUN=Path(td); p=RUN/'journal.json'; called=[]
            async def fake_cycle(broker,seconds):
                assert not p.exists() and seconds>0
                called.append(seconds)
                p.write_text(json.dumps(good))
                if len(called)==2: (RUN/'STOP_CONTINUOUS').touch()
            v=SimpleNamespace(JOURNAL=p,HOLD=300,Broker=Mock,run=fake_cycle)
            expiry=time.time()+1000
            with patch(__name__+'.approved_expiry',return_value=expiry),patch(__name__+'.time.sleep'),patch(__name__+'.emit'):
                continuous(v,expiry)
            assert len(called)==2 and not p.exists()
            assert len(list((RUN/'continuous_journals').iterdir()))==2
    finally: RUN=old_run
    emit('CONTINUOUS_SELFTEST_OK',scope='two_serial_cycles_terminal_archive_partial_exit_no_fill_abort_unresolved_and_account_guard')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--selftest',action='store_true'); p.add_argument('--real',action='store_true'); args=p.parse_args()
    if args.selftest: selftest(); return
    if not args.real: p.error('Explicit --real required')
    v5=load_v5()
    with (RUN/'real.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            continuous(v5,approved_expiry(v5))
        except KeyboardInterrupt:
            emit('INTERRUPTED_CHECK_OKX',journal=str(v5.JOURNAL)); raise SystemExit(130)
        except Exception as e:
            emit('CONTINUOUS_HALTED',error_type=type(e).__name__,reason=str(e) if isinstance(e,RuntimeError) else 'Check OKX and journal',journal=str(v5.JOURNAL)); raise SystemExit(1)

if __name__=='__main__': main()
