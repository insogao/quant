"""CPU-only, fail-closed JSONL hash chains. No research data is loaded on import."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np
from scipy.stats import rankdata


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def exclusive(path):
    """Fail immediately on contention; abandoned locks require operator inspection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        os.fsync(fd)
        yield
    finally:
        os.close(fd)
        path.unlink()


class Chain:
    def __init__(self, path):
        self.path = Path(path)

    def read(self, expected_head=None):
        rows, prev = [], '0' * 64
        if self.path.exists():
            with self.path.open('rb') as stream:
                for line in stream:
                    if not line.endswith(b'\n'):
                        raise ValueError('Incomplete ledger record')
                    row = json.loads(line)
                    digest = row.pop('hash')
                    if row['prev_hash'] != prev or row['seq'] != len(rows):
                        raise ValueError('Broken hash chain')
                    if hashlib.sha256(canonical(row)).hexdigest() != digest:
                        raise ValueError('Tampered ledger record')
                    row['hash'] = digest
                    rows.append(row)
                    prev = digest
        if expected_head is not None and prev != expected_head:
            raise ValueError('External head mismatch (truncation or rewrite)')
        return rows

    def append(self, payload, unique=()):
        if {'hash', 'prev_hash', 'seq'} & payload.keys():
            raise ValueError('Reserved chain fields')
        with exclusive(str(self.path) + '.lock'):
            rows = self.read()
            if unique and any(all(r.get(k) == payload.get(k) for k in unique) for r in rows):
                raise ValueError('Duplicate ledger entry')
            row = {**payload, 'seq': len(rows), 'prev_hash': rows[-1]['hash'] if rows else '0'*64}
            row['hash'] = hashlib.sha256(canonical(row)).hexdigest()
            with self.path.open('ab') as stream:
                stream.write(canonical(row) + b'\n')
                stream.flush()
                os.fsync(stream.fileno())
            return row


def metrics(prediction, truth, probability=None):
    p, y = np.asarray(prediction, float), np.asarray(truth, float)
    if p.ndim != 1 or p.shape != y.shape or len(p) < 3 or not np.isfinite([p, y]).all():
        raise ValueError('At least three aligned finite observations required')
    def corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])
    out = dict(n=len(p), ic=corr(p, y), rank_ic=corr(rankdata(p), rankdata(y)),
               mse=float(np.mean((p-y)**2)), calibration_bias=float(np.mean(p-y)))
    if probability is not None:
        q = np.asarray(probability, float)
        if q.shape != y.shape or not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
            raise ValueError('Invalid probabilities')
        event = (y > 0).astype(float)
        out['brier'] = float(np.mean((q-event)**2))
        out['probability_bias'] = float(np.mean(q-event))
        bins = np.minimum((q*10).astype(int), 9)
        out['ece'] = float(sum(np.mean(bins == b)*abs(q[bins == b].mean()-event[bins == b].mean())
                               for b in np.unique(bins)))
    return out


class PredictionLedger:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.predictions = Chain(self.directory/'predictions.jsonl')
        self.scores = Chain(self.directory/'scores.jsonl')
        self.pairs = Chain(self.directory/'pairs.jsonl')

    def register(self, model_id, code_sha256, config_sha256, signal_date, generated_at,
                 prediction_file, sessions, horizon=6):
        dates = [str(d)[:10] for d in sessions]
        if dates != sorted(set(dates)) or horizon < 1:
            raise ValueError('Sorted unique trading calendar and positive horizon required')
        maturity = dates[dates.index(signal_date) + horizon]
        stamp = datetime.fromisoformat(generated_at)
        if stamp.tzinfo is None or stamp > datetime.now(timezone.utc) or stamp.date().isoformat() > signal_date:
            raise ValueError('Generation timestamp must be timezone-aware, no later than signal day/now')
        for digest in [code_sha256, config_sha256]:
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Expected SHA-256')
        path = Path(prediction_file).resolve()
        return self.predictions.append(dict(model_id=model_id, code_sha256=code_sha256,
            config_sha256=config_sha256, signal_date=signal_date, generated_at=generated_at,
            prediction_file=str(path), prediction_sha256=file_sha256(path), mature_on=maturity,
            horizon=horizon, calendar_sha256=hashlib.sha256(canonical(dates)).hexdigest()),
            unique=('model_id', 'signal_date'))

    def _inputs(self, model_id, signal_date, labels):
        rows = self.predictions.read()
        entry = next(r for r in rows if r['model_id'] == model_id and r['signal_date'] == signal_date)
        # Conservative: score only after the entire maturity day has ended (UTC).
        if datetime.now(timezone.utc).date().isoformat() <= entry['mature_on']:
            raise ValueError('Labels have not matured')
        if file_sha256(entry['prediction_file']) != entry['prediction_sha256']:
            raise ValueError('Prediction artifact changed')
        records = json.loads(Path(entry['prediction_file']).read_text(encoding='utf-8'))
        symbols = [r['symbol'] for r in records]
        if len(set(symbols)) != len(symbols) or set(symbols) != set(labels):
            raise ValueError('Require unique exact matched symbol universe')
        p = [r['prediction'] for r in records]
        q = [r['probability'] for r in records] if all('probability' in r for r in records) else None
        y = [labels[s] for s in symbols]
        return entry, symbols, p, q, y

    def score(self, model_id, signal_date, labels):
        entry, symbols, p, q, y = self._inputs(model_id, signal_date, labels)
        return self.scores.append(dict(model_id=model_id, signal_date=signal_date,
            prediction_hash=entry['hash'], labels_sha256=hashlib.sha256(canonical(labels)).hexdigest(),
            scored_at=datetime.now(timezone.utc).isoformat(), metrics=metrics(p, y, q)),
            unique=('model_id', 'signal_date'))

    def compare(self, challenger, champion, signal_date, labels):
        a = self._inputs(challenger, signal_date, labels)
        b = self._inputs(champion, signal_date, labels)
        if a[0]['mature_on'] != b[0]['mature_on'] or a[0]['horizon'] != b[0]['horizon']:
            raise ValueError('Paired horizons differ')
        ma, mb = metrics(a[2], a[4], a[3]), metrics(b[2], b[4], b[3])
        if ma['ic'] is None or mb['ic'] is None:
            raise ValueError('Undefined paired IC')
        return self.pairs.append(dict(challenger=challenger, champion=champion,
            signal_date=signal_date, mature_on=a[0]['mature_on'],
            challenger_hash=a[0]['hash'], champion_hash=b[0]['hash'],
            labels_sha256=hashlib.sha256(canonical(labels)).hexdigest(),
            ic_difference=ma['ic']-mb['ic'], mse_improvement=mb['mse']-ma['mse'],
            challenger_metrics=ma, champion_metrics=mb), unique=('challenger', 'champion', 'signal_date'))


def paired_evidence(chain, challenger, champion, alpha=.05):
    """Fixed mixture of bounded betting martingales; chronological, nonoverlapping labels."""
    if not 0 < alpha < 1:
        raise ValueError('Invalid alpha')
    rows = sorted([r for r in chain.read() if r['challenger'] == challenger and r['champion'] == champion],
                  key=lambda r: r['signal_date'])
    logs = np.zeros(3)
    previous_end = ''
    path = []
    for row in rows:
        if row['signal_date'] <= previous_end:
            raise ValueError('Overlapping outcomes: predeclare a nonoverlapping comparison schedule')
        previous_end = row['mature_on']
        x = row['ic_difference']/2
        if not math.isfinite(x) or abs(x) > 1+1e-12:
            raise ValueError('IC difference outside bounds')
        logs += np.log1p(np.array([.1, .25, .5])*x)
        m = float(max(logs))
        log_e = m + math.log(float(np.exp(logs-m).mean()))
        path.append(dict(signal_date=row['signal_date'], log_e=log_e,
                         e_value=math.exp(min(log_e, 709))))
    return dict(days=len(rows), path=path, reject=any(r['log_e'] >= math.log(1/alpha) for r in path))
