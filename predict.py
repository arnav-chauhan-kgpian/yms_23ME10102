#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will move more than 2% from the previous close.

Interface (called once per date by evaluator/run_evaluation.py):
  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR
"""
import argparse
import csv
import glob
import json
import math
import os


HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS_PATH = os.path.join(HERE, 'model_params.json')


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def load_model_params():
    with open(PARAMS_PATH, 'r') as f:
        return json.load(f)


def build_stock_history(hist_dir, target_date):
    """Read all historical info files with date <= target_date and collect causal per-stock series."""
    files = sorted(glob.glob(os.path.join(hist_dir, '*_n50.info.csv')))
    history = {}
    today_rows = None

    for path in files:
        fname = os.path.basename(path)
        d = fname[:8]
        if d > target_date:
            continue
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
        if d == target_date:
            today_rows = rows
        for r in rows:
            name = r['name']
            pclose = num(r.get('pclose'))
            phi = num(r.get('phi'))
            plo = num(r.get('plo'))
            vix = num(r.get('vix'))
            vix_1m = num(r.get('vix_1m'))
            vix_3m = num(r.get('vix_3m'))
            vix_zs = num(r.get('vix_zscore_smooth'))
            vix_zr = num(r.get('vix_zscore_raw'))

            prev_range = None
            if pclose and pclose > 0 and phi is not None and plo is not None:
                prev_range = max(0.0, (phi - plo) / pclose)

            vix_imp = vix if vix is not None else vix_1m
            entry = history.setdefault(name, {
                'ranges': [],
                'last_unmasked': None,
            })
            if prev_range is not None:
                entry['ranges'].append(prev_range)
            if vix_imp is not None:
                entry['last_unmasked'] = {
                    'vix_imp': vix_imp,
                    'vix_3m': vix_3m,
                    'vix_zscore_smooth': vix_zs,
                    'vix_zscore_raw': vix_zr,
                    'prev_range': prev_range,
                }

    return today_rows, history


def load_user_info(path, target_date):
    """Optionally load user_historical_info.csv rows for target_date (never reading future dates)."""
    if not path or not os.path.exists(path):
        return {}
    out = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('date') == target_date:
                out[r['name']] = r
    return out


def compute_features(row, stock_hist):
    pclose = num(row.get('pclose'))
    phi = num(row.get('phi'))
    plo = num(row.get('plo'))
    vix = num(row.get('vix'))
    vix_1m = num(row.get('vix_1m'))
    vix_3m = num(row.get('vix_3m'))
    vix_zs = num(row.get('vix_zscore_smooth'))
    vix_zr = num(row.get('vix_zscore_raw'))

    vix_imp = vix if vix is not None else vix_1m
    prev_range = None
    if pclose and pclose > 0 and phi is not None and plo is not None:
        prev_range = max(0.0, (phi - plo) / pclose)

    # Fallback to most recent unmasked historical observation <= target_date if today's row is masked
    last = stock_hist.get('last_unmasked') if stock_hist else None
    if vix_imp is None and last is not None:
        vix_imp = last['vix_imp']
        if vix_3m is None:
            vix_3m = last['vix_3m']
        if vix_zs is None:
            vix_zs = last['vix_zscore_smooth']
        if vix_zr is None:
            vix_zr = last['vix_zscore_raw']
        if prev_range is None:
            prev_range = last['prev_range']

    ranges = stock_hist.get('ranges', []) if stock_hist else []
    roll10_range = sum(ranges[-10:]) / len(ranges[-10:]) if ranges else None

    log_daily_vol = math.log(max(vix_imp / 100.0 / math.sqrt(252.0), 1e-4)) if vix_imp is not None else None
    log_roll10_range = math.log1p(max(roll10_range, 0.0)) if roll10_range is not None else None
    log_prev_range = math.log1p(max(prev_range, 0.0)) if prev_range is not None else None
    vol_ratio_3m = (vix_imp / vix_3m) if (vix_imp is not None and vix_3m and vix_3m > 0) else None

    return [
        log_daily_vol,
        vix_zs,
        vix_zr,
        log_roll10_range,
        log_prev_range,
        vol_ratio_3m,
    ]


def predict_prob(feats, params):
    z = params['intercept']
    for val, med, mean, scale, coef in zip(
        feats,
        params['medians'],
        params['means'],
        params['scales'],
        params['coefs'],
    ):
        x = med if val is None else val
        x_std = (x - mean) / scale if scale > 0 else 0.0
        z += coef * x_std
    return sigmoid(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    params = load_model_params()
    today_rows, history = build_stock_history(a.historical_info, a.date)
    if today_rows is None:
        info_path = os.path.join(a.historical_info, a.date + '_n50.info.csv')
        with open(info_path, newline='') as f:
            today_rows = list(csv.DictReader(f))

    _ = load_user_info(a.user_historical_info, a.date)
    threshold = params['threshold']

    out_rows = []
    for r in today_rows:
        name = r['name']
        feats = compute_features(r, history.get(name))
        prob = predict_prob(feats, params)
        out_rows.append({'name': name, 'prediction': bool(prob >= threshold)})

    os.makedirs(a.out_dir, exist_ok=True)
    out_path = os.path.join(a.out_dir, a.date + '.predictions.csv')
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(out_rows)


if __name__ == '__main__':
    main()
