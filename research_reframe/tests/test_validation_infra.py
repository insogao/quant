"""Synthetic fixtures only. Never open a real holdout file."""
from dataclasses import replace
from datetime import date
import hashlib
import json
from pathlib import Path
import numpy as np
import polars as pl
import pytest
from research_reframe.ledger.core import Chain, PredictionLedger, canonical, file_sha256, paired_evidence
from research_reframe.holdout import gatekeeper as gate
from research_reframe.nullmarket import MarketConfig, generate, can_sell


def test_chain_tamper_duplicate_and_anchor(tmp_path):
    c = Chain(tmp_path/'a.jsonl')
    row = c.append({'id': 1}, unique=('id',))
    with pytest.raises(ValueError, match='Duplicate'):
        c.append({'id': 1}, unique=('id',))
    c.path.write_bytes(c.path.read_bytes().replace(b'"id":1', b'"id":2'))
    with pytest.raises(ValueError, match='Tampered'):
        c.append({'id': 3})
    c.path.write_bytes(b'')
    with pytest.raises(ValueError, match='head mismatch'):
        c.read(expected_head=row['hash'])


def register(ledger, tmp_path, model, future=False):
    p = tmp_path/(model+'.json')
    p.write_text(json.dumps([{'symbol': str(i), 'prediction': float(i)*(1 if model=='a' else -1),
                             'probability': .2*i} for i in range(4)]), encoding='utf-8')
    dates = ['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-06', '2020-01-07', '2020-01-08',
             '2099-01-01' if future else '2020-01-09']
    return ledger.register(model, 'a'*64, 'b'*64, dates[0], '2020-01-01T01:00:00+00:00', p, dates)


def test_prediction_score_and_pair(tmp_path):
    ledger = PredictionLedger(tmp_path/'ledger')
    register(ledger, tmp_path, 'a')
    register(ledger, tmp_path, 'b')
    labels = {str(i): float(i) for i in range(4)}
    score = ledger.score('a', '2020-01-01', labels)
    assert score['metrics']['ic'] == pytest.approx(1)
    assert 'brier' in score['metrics'] and 'ece' in score['metrics']
    pair = ledger.compare('a', 'b', '2020-01-01', labels)
    assert pair['ic_difference'] == pytest.approx(2)
    assert paired_evidence(ledger.pairs, 'a', 'b')['path'][0]['e_value'] == pytest.approx((1.1+1.25+1.5)/3)
    with pytest.raises(ValueError, match='Duplicate'):
        ledger.score('a', '2020-01-01', labels)
    with pytest.raises(ValueError, match='Duplicate'):
        register(ledger, tmp_path, 'a')
    with pytest.raises(ValueError, match='universe'):
        ledger.compare('a', 'b', '2020-01-01', {'0': 1.})
    (tmp_path/'a.json').write_text('[]')
    with pytest.raises(ValueError, match='artifact changed'):
        ledger.score('a', '2020-01-01', labels)


def test_immature_forbidden(tmp_path):
    ledger = PredictionLedger(tmp_path/'ledger')
    register(ledger, tmp_path, 'a', future=True)
    with pytest.raises(ValueError, match='not matured'):
        ledger.score('a', '2020-01-01', {str(i): float(i) for i in range(4)})


def test_evidence_overlap(tmp_path):
    chain = Chain(tmp_path/'pairs.jsonl')
    for day in ['2020-01-01', '2020-01-02']:
        chain.append(dict(challenger='a', champion='b', signal_date=day, mature_on='2020-01-09', ic_difference=.1))
    with pytest.raises(ValueError, match='Overlapping'):
        paired_evidence(chain, 'a', 'b')


def gate_fixture(tmp_path):
    source = tmp_path/'synthetic.parquet'
    pl.DataFrame({'date': [date(2026,10,1)]*4, 'prediction': [0.,1.,2.,3.],
                  'truth': [0.,1.,2.,3.]}).write_parquet(source)
    manifests = tmp_path/'manifests'
    manifests.mkdir()
    (manifests/'synthetic_sha256.txt').write_text(file_sha256(source)+' *synthetic.parquet\n')
    protocol = tmp_path/'protocol.json'
    spec = dict(protocol_id='synthetic-1', frozen=True, code_sha256=file_sha256(gate.__file__),
                config={}, scoring_rule='pooled-v1', stopping_rule='one batch', required_days=1,
                files=['synthetic.parquet'], metrics=['ic','mse'], date_column='date',
                prediction_column='prediction', truth_column='truth')
    protocol.write_bytes(canonical(spec))
    attempts = tmp_path/'attempts.jsonl'
    attempts.write_bytes(canonical(dict(protocol_id=spec['protocol_id'], status='frozen',
        protocol_sha256=file_sha256(protocol), protocol_file=str(protocol.resolve())))+b'\n')
    kwargs = dict(root=tmp_path, attempts=attempts, manifest_dir=manifests, ledger_dir=tmp_path/'ledger')
    return protocol, source, kwargs


def test_gate_once_and_metrics_only(tmp_path):
    protocol, _, kwargs = gate_fixture(tmp_path)
    assert gate.run(protocol, **kwargs) == {'ic': pytest.approx(1), 'mse': 0.}
    with pytest.raises(PermissionError, match='consumed'):
        gate.run(protocol, **kwargs)
    assert [r['event'] for r in Chain(tmp_path/'ledger/access.jsonl').read()] == ['reserved','completed']


def test_gate_hash_failure_consumes_access(tmp_path):
    protocol, source, kwargs = gate_fixture(tmp_path)
    with source.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(PermissionError, match='SHA-256 mismatch'):
        gate.run(protocol, **kwargs)
    with pytest.raises(PermissionError, match='consumed'):
        gate.run(protocol, **kwargs)


def test_gate_registration_mismatch_before_read(tmp_path, monkeypatch):
    protocol, _, kwargs = gate_fixture(tmp_path)
    protocol.write_bytes(protocol.read_bytes()+b' ')
    import pyarrow.parquet as pq
    monkeypatch.setattr(pq, 'ParquetFile', lambda *a, **k: pytest.fail('Unexpected data read'))
    with pytest.raises(PermissionError, match='registration'):
        gate.run(protocol, **kwargs)
    assert not (tmp_path/'ledger/access.jsonl').exists()


def test_gate_raw_bars_and_frozen_predictions(tmp_path):
    protocol, source, kwargs = gate_fixture(tmp_path)
    rows = [{'ts': int(np.datetime64(day+'T07:00:00', 'ms').astype('int64')), 'symbol': str(i),
             'close': 10. if day=='2026-10-01' else 10.+(i-1)}
            for day in ['2026-10-01','2026-10-02'] for i in range(3)]
    pl.DataFrame(rows).write_parquet(source)
    pred = tmp_path/'pred.parquet'
    pl.DataFrame({'date': [date(2026,10,1)]*3, 'symbol': ['0','1','2'],
                  'prediction': [-.1,0.,.1]}).write_parquet(pred)
    (kwargs['manifest_dir']/'synthetic_sha256.txt').write_text(file_sha256(source)+' *synthetic.parquet\n')
    spec = json.loads(protocol.read_bytes())
    spec.update(scoring_rule='daily-close-v1', symbol_column='symbol', price_column='close',
                timestamp_column='ts', timestamp_unit='ms', prediction_file='pred.parquet',
                prediction_sha256=file_sha256(pred), config={'horizon': 1})
    protocol.write_bytes(canonical(spec))
    kwargs['attempts'].write_bytes(canonical(dict(protocol_id=spec['protocol_id'], status='frozen',
        protocol_sha256=file_sha256(protocol), protocol_file=str(protocol.resolve())))+b'\n')
    result = gate.run(protocol, **kwargs)
    assert result['ic'] == pytest.approx(1)
    assert result['mse'] < 1e-20


def test_chain_lock_and_partial_record(tmp_path):
    c = Chain(tmp_path/'a.jsonl')
    Path(str(c.path)+'.lock').write_text('other writer')
    with pytest.raises(FileExistsError):
        c.append({'id':1})
    Path(str(c.path)+'.lock').unlink()
    c.path.write_bytes(b'{')
    with pytest.raises(ValueError, match='Incomplete'):
        c.append({'id':1})


@pytest.mark.parametrize('value', ['2026-10-01','20261001','2099-01-01',None,'bad'])
def test_guard(value):
    with pytest.raises(PermissionError):
        gate.forbid_holdout([value])
    gate.forbid_holdout(['2026-09-30', date(2020,1,1)])


def test_market_constraints_and_schema():
    panel, oracle = generate(MarketConfig(days=180, stocks=48))
    assert panel.width == 56
    assert panel.schema['bars'] == pl.UInt32
    q = panel.join(oracle.with_columns(pl.col('date').str.to_date()), on=['symbol','date'])
    for col in ['open','high','low','close']:
        assert q.select(((pl.col(col) >= pl.col('lower')-1e-5)&(pl.col(col) <= pl.col('upper')+1e-5)).all()).item()
    assert q.select(((pl.col('high')>=pl.max_horizontal('open','close')) &
                     (pl.col('low')<=pl.min_horizontal('open','close'))).all()).item()
    assert oracle['suspended'].sum() > 0
    assert len(panel) == len(oracle)-oracle['suspended'].sum()
    for kind in range(3):
        assert len(q.filter(pl.col('limit_event') & (pl.col('event_kind')==kind))) > 0
    one = q.filter(pl.col('limit_event') & (pl.col('event_kind')==2))
    assert one.select((pl.col('high')==pl.col('low')).all()).item()
    assert not can_sell(2,2) and can_sell(2,3)
    assert np.corrcoef(q['amount'], q['ret1'].abs().fill_null(0))[0,1] > .15
    assert generate(MarketConfig(days=12, stocks=8))[0].equals(generate(MarketConfig(days=12, stocks=8))[0])


def test_null_and_injected_recovery():
    # Unit test, not a strategy backtest: iid +/-1 feature and known return moment.
    # Disable rare limit/halts for a precisely interpretable injection coefficient.
    base = MarketConfig(days=700, stocks=96, suspension_rate=0., limit_event_rate=0.)
    null, _ = generate(base)
    injected, _ = generate(replace(base, signal_strength=.0015))
    def slope(panel):
        q = panel.select('min_skew','hold_resid1').drop_nulls().to_numpy()
        return np.cov(q.T, ddof=0)[0,1]/np.var(q[:,0])
    assert abs(slope(null)) < .0005
    assert slope(injected) == pytest.approx(.0015, abs=.0005)
    # Multiple causal observables against next open-to-open residual, after warmup.
    q = null.filter(pl.col('day_id')>30).select('hold_resid1','ret1','log_amount','vol20','min_skew').drop_nulls().to_numpy()
    assert np.max(np.abs(np.corrcoef(q.T)[0,1:])) < .035


def test_full_null_with_halts_limits_and_board_reform():
    panel, _ = generate(MarketConfig(days=600, stocks=96))
    q = panel.filter(pl.col('day_id')>30).select('hold_resid1','ret1','log_amount','vol20','min_skew').drop_nulls().to_numpy()
    assert np.max(np.abs(np.corrcoef(q.T)[0,1:])) < .035
    _, audit = generate(MarketConfig(days=20, stocks=12, start='2020-08-10'))
    chinext = audit.filter(pl.col('symbol').str.starts_with('300'))
    assert chinext.filter(pl.col('date')<'2020-08-24')['limit_rate'].unique().to_list() == [.1]
    assert chinext.filter(pl.col('date')>='2020-08-24')['limit_rate'].unique().to_list() == [.2]
