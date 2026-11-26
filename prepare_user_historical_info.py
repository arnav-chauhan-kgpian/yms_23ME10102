#!/usr/bin/env python3
"""Build user_historical_info.csv covering every date in data/all_dates.txt and stock in data/n50_names.txt.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

All features here are strictly known before 09:15 on the corresponding trading day (no look-ahead).
"""
import argparse
import csv
import datetime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()

    with open(a.dates, newline='') as f:
        dates = f.read().split()
    with open(a.names, newline='') as f:
        names = f.read().split()

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'weekday'])
        for d in dates:
            weekday = datetime.datetime.strptime(d, '%Y%m%d').weekday()
            for n in names:
                w.writerow([d, n, weekday])

    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
