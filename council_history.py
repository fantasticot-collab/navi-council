"""Fold verified ledger entries into per-effort history. No network or model calls.
Usage: python council_history.py nvidia=medium,groq_high=medium < records.jsonl
One review_metric object per line, or NAVI_REVIEW_V1 followed by the object.
Run with verified, same-model records only. Keep original evidence in Drive.
"""
import json
import sys
import time

def history(records, choices, now):
    unique = {}
    for rec in records:
        uid = rec['uid']
        if not isinstance(uid,str) or len(uid)!=24 or any(c not in '0123456789abcdef' for c in uid):
            raise ValueError('invalid uid')
        if uid in unique and unique[uid]!=rec:
            raise ValueError('conflicting evidence')
        if (rec['v']!=1 or type(rec['ts'])!=int or rec['ts']>now or
            type(rec['ms'])!=int or not 0<=rec['ms']<=600000 or
            rec['category'] not in ('usable','timeouts','cancelled','other_errors')):
            raise ValueError('invalid metric')
        unique[uid]=rec
    totals={}
    for rec in sorted(unique.values(),key=lambda r:(r['ts'],r['uid']),reverse=True):
        k=rec['key']
        if k not in choices or rec['effort']!=choices[k] or rec['ts']<now-7*86400:
            continue
        row=totals.setdefault(k,[0,0,0])
        if row[0]<100:
            row[0]+=1
            row[1]+=int(rec['category']=='usable')
            row[2]+=rec['ms']
    parts=[k+'='+'/'.join(map(str,totals[k])) for k in choices if k in totals]
    return '[HIST:'+','.join(parts)+']' if parts else ''

if __name__=='__main__':
    choices=dict(item.split('=') for item in sys.argv[1].split(','))
    print(history((json.loads(line.removeprefix('NAVI_REVIEW_V1 ')) for line in sys.stdin if line.strip()),
                  choices,int(time.time())))
