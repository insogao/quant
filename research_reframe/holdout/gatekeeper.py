"""One-use, frozen-protocol holdout reader. Import performs no I/O."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import polars as pl
from research_reframe.ledger.core import Chain, canonical, exclusive, file_sha256, metrics

CUTOFF = '2026-10-01'
ROOT = Path(__file__).resolve().parents[2]


def score_daily_bars(frame, spec, root):
    """Frozen close-to-close target, exact matched immutable predictions; no model callback."""
    horizon = spec['config'].get('horizon', 1)
    if not isinstance(horizon, int) or not 1 <= horizon <= 20:
        raise ValueError('Invalid frozen label horizon')
    prediction_file = (root/spec['prediction_file']).resolve()
    if prediction_file.stat().st_size > 32*1024**2 or file_sha256(prediction_file) != spec['prediction_sha256']:
        raise ValueError('Frozen prediction artifact mismatch or size limit')
    prediction = pl.read_parquet(prediction_file).with_columns(pl.col('date').cast(pl.Date))
    time_key = spec.get('timestamp_column', spec.get('date_column'))
    if frame.select(pl.struct(spec['symbol_column'], time_key).is_duplicated().any()).item():
        raise ValueError('Duplicate input bars; freeze one authoritative source')
    if prediction.select(pl.struct('date','symbol').is_duplicated().any()).item():
        raise ValueError('Duplicate frozen predictions')
    if prediction.filter(pl.col('date') < pl.lit(CUTOFF).str.to_date()).height:
        raise ValueError('Prediction file includes dates outside sealed scope')
    if 'timestamp_column' in spec:
        if spec['timestamp_unit'] not in ('ms','us','ns','s'):
            raise ValueError('Invalid timestamp unit')
        frame = frame.with_columns(pl.from_epoch(spec['timestamp_column'], time_unit=spec['timestamp_unit'])
             .dt.replace_time_zone('UTC').dt.convert_time_zone('Asia/Shanghai').dt.date().alias('_date'))
        frame = frame.sort(spec['timestamp_column'])
    else:
        frame = frame.with_columns(pl.col(spec['date_column']).cast(pl.Date).alias('_date'))
    frame = frame.filter(pl.col('_date') >= pl.lit(CUTOFF).str.to_date())
    daily = frame.group_by('_date', spec['symbol_column'], maintain_order=True).agg(
        pl.col(spec['price_column']).last().alias('_close')).rename({spec['symbol_column']: 'symbol', '_date': 'date'})
    if daily.filter(~pl.col('_close').is_finite() | (pl.col('_close') <= 0)).height:
        raise ValueError('Invalid daily close')
    calendar = daily.select('date').unique().sort('date').with_row_index('_day')
    daily = daily.join(calendar, on='date').sort(['symbol','date']).with_columns(
        (pl.col('_close').shift(-horizon).over('symbol')/pl.col('_close')-1).alias('_truth'),
        (pl.col('_day').shift(-horizon).over('symbol')-pl.col('_day')).alias('_span'))
    scored = prediction.join(daily.select('date','symbol','_truth','_span'), on=['date','symbol'], how='left')
    if scored['_truth'].null_count() or scored.filter(pl.col('_span') != horizon).height:
        raise ValueError('Missing/noncontiguous mature labels for frozen predictions')
    if scored['date'].n_unique() != spec['required_days']:
        raise ValueError('Declared prediction day count mismatch')
    return metrics(scored[spec['prediction_column']].to_numpy(), scored['_truth'].to_numpy(),
                   scored[spec['probability_column']].to_numpy() if 'probability_column' in spec else None)


def forbid_holdout(dates):
    """Call before loading requested dates and again on the loaded date column.

    Accept ISO dates, date objects or YYYYMMDD strings. Unknown/missing dates fail closed.
    This cooperative guard cannot sandbox arbitrary Python or enforce filesystem ACLs.
    """
    from datetime import date
    for value in dates:
        text = str(value)
        if len(text) == 8 and text.isdigit():
            text = f'{text[:4]}-{text[4:6]}-{text[6:]}'
        try:
            day = date.fromisoformat(text[:10]).isoformat()
        except ValueError as exc:
            raise PermissionError('Missing or invalid date') from exc
        if day >= CUTOFF:
            raise PermissionError('Sealed date: use gatekeeper with frozen protocol')


def manifest_hashes(directory, root):
    out = {}
    for manifest in sorted(Path(directory).glob('*_sha256.txt')):
        for line in manifest.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            name = name.lstrip('*')
            path = (Path(root)/name).resolve()
            if not path.is_relative_to(Path(root).resolve()):
                raise ValueError('Manifest path escapes root')
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('Malformed SHA-256 manifest')
            if path in out and out[path] != digest:
                raise ValueError('Conflicting manifests')
            out[path] = digest
    return out


def run(protocol_file, *, root=ROOT, attempts=None, manifest_dir=None, ledger_dir=None):
    root = Path(root).resolve()
    attempts = Path(attempts or root/'research_reframe/research_log/attempts.jsonl')
    manifest_dir = Path(manifest_dir or root/'research_reframe/holdout')
    ledger_dir = Path(ledger_dir or root/'research_reframe/ledger/holdout_access')
    protocol_path = Path(protocol_file).resolve()
    raw = protocol_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw)
    required = {'protocol_id', 'frozen', 'code_sha256', 'config', 'scoring_rule', 'stopping_rule',
                'required_days', 'files', 'metrics', 'prediction_column'}
    if not required <= spec.keys() or spec['frozen'] is not True:
        raise ValueError('Incomplete frozen protocol')
    if spec['code_sha256'] != file_sha256(__file__):
        raise ValueError('Frozen gatekeeper code hash mismatch')
    if spec['scoring_rule'] not in ('pooled-v1', 'daily-close-v1') or spec['stopping_rule'] != 'one batch':
        raise ValueError('Unsupported frozen scoring/stopping rule')
    if not isinstance(spec['config'], dict):
        raise ValueError('Protocol config must be an object')
    if spec['scoring_rule'] == 'daily-close-v1':
        extra = {'symbol_column', 'price_column', 'prediction_file', 'prediction_sha256'}
        if 'timestamp_column' in spec:
            extra |= {'timestamp_column', 'timestamp_unit'}
        else:
            extra.add('date_column')
    else:
        extra = {'date_column', 'truth_column'}
    if not extra <= spec.keys():
        raise ValueError('Incomplete frozen scoring columns')
    allowed = {'ic', 'rank_ic', 'mse', 'calibration_bias', 'brier', 'probability_bias', 'ece'}
    if not spec['metrics'] or not set(spec['metrics']) <= allowed or spec['required_days'] < 1:
        raise ValueError('Invalid declared metrics or day count')
    registrations = [json.loads(line) for line in attempts.read_text(encoding='utf-8').splitlines() if line.strip()]
    matches = [r for r in registrations if r.get('status') == 'frozen'
               and r.get('protocol_id') == spec['protocol_id']
               and r.get('protocol_sha256') == digest
               and r.get('protocol_file') == str(protocol_path)]
    if len(matches) != 1:
        raise PermissionError('Protocol must have exactly one matching frozen registration')
    access = Chain(ledger_dir/'access.jsonl')
    results = Chain(ledger_dir/'results.jsonl')
    # Lock includes validation, durable reservation, reading, scoring and output.
    with exclusive(ledger_dir/'gate.lock'):
        history = access.read()
        if any(r.get('protocol_id') == spec['protocol_id'] or r.get('protocol_sha256') == digest for r in history):
            raise PermissionError('Protocol already consumed (including failed/crashed accesses)')
        results.read()
        hashes = manifest_hashes(manifest_dir, root)
        paths = [(root/p).resolve() for p in spec['files']]
        if not paths or len(paths) != len(set(paths)) or any(p not in hashes for p in paths):
            raise PermissionError('Every unique input must appear in sealed SHA-256 manifests')
        meta = dict(protocol_id=spec['protocol_id'], protocol_sha256=digest,
                    timestamp=datetime.now(timezone.utc).isoformat())
        access.append({**meta, 'event': 'reserved', 'files': [str(p) for p in paths]})
        try:
            if spec['scoring_rule'] == 'daily-close-v1':
                columns = [spec.get('timestamp_column', spec.get('date_column')), spec['symbol_column'], spec['price_column']]
            else:
                columns = list(dict.fromkeys([spec['date_column'], spec['prediction_column'], spec['truth_column']]
                              + ([spec['probability_column']] if 'probability_column' in spec else [])))
            frames = []
            total_bytes = 0
            decoded_bytes = 0
            total_rows = 0
            for path in paths:
                # Same open handle for hashing and decoding; no second pathname lookup.
                with path.open('rb') as stream:
                    h = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        total_bytes += len(chunk)
                        if total_bytes > 128*1024**2:
                            raise ValueError('128 MiB compressed input budget exceeded')
                        h.update(chunk)
                    if h.hexdigest() != hashes[path]:
                        raise PermissionError('Sealed file SHA-256 mismatch')
                    stream.seek(0)
                    import pyarrow.parquet as pq
                    reader = pq.ParquetFile(stream)
                    total_rows += reader.metadata.num_rows
                    decoded_bytes += sum(reader.metadata.row_group(i).total_byte_size for i in range(reader.metadata.num_row_groups))
                    if total_rows > 1_000_000 or decoded_bytes > 256*1024**2 or reader.metadata.serialized_size > 16*1024**2:
                        raise ValueError('Input row/metadata budget exceeded')
                    frame = pl.from_arrow(reader.read(columns=columns, use_threads=False))
                    frames.append(frame)
            frame = pl.concat(frames)
            if len(frame) > 1_000_000:
                raise ValueError('Aggregate row budget exceeded')
            if spec['scoring_rule'] == 'daily-close-v1':
                all_metrics = score_daily_bars(frame, spec, root)
            else:
                frame = frame.with_columns(pl.col(spec['date_column']).cast(pl.String).str.slice(0, 10).str.to_date().alias('_date'))
                frame = frame.filter(pl.col('_date') >= pl.lit(CUTOFF).str.to_date())
                if frame['_date'].null_count() or frame['_date'].n_unique() != spec['required_days']:
                    raise ValueError('Declared sealed day count mismatch')
                all_metrics = metrics(frame[spec['prediction_column']].to_numpy(), frame[spec['truth_column']].to_numpy(),
                             frame[spec['probability_column']].to_numpy() if 'probability_column' in spec else None)
            if any(k not in all_metrics for k in spec['metrics']):
                raise ValueError('Probability metrics require probability_column')
            output = {k: all_metrics[k] for k in spec['metrics']}
            result = results.append({**meta, 'metrics': output}, unique=('protocol_id',))
            access.append({**meta, 'event': 'completed', 'result_hash': result['hash']})
            return output
        except Exception as exc:
            access.append({**meta, 'event': 'failed', 'error_type': type(exc).__name__})
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('protocol')
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.protocol), allow_nan=False))
    except Exception as exc:
        # Do not expose source values via error messages or tracebacks.
        parser.exit(1, f'gatekeeper failed: {type(exc).__name__}\n')
