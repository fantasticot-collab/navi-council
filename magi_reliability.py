"""MAGI selection metrics; no network, prompts, identities or vote content stored."""
import json
import math
import os
import random
import tempfile

WINDOW = 30
BOOL_FIELDS = ('attempted', 'http_ok', 'usable', 'valid', 'vote', 'pending')


def reliability(history, sessions):
    # Two successes and two failures as a neutral prior; unknown is not success.
    def rate(rows, field):
        observed = [r[field] for r in rows if type(r.get(field)) is bool]
        return (sum(observed) + 2) / (len(observed) + 4)

    rows = [r for r in history[-WINDOW:] if r.get('attempted') is not False]
    attempted = [r for r in rows if r.get('attempted') is True]
    attendance = rate(attempted, 'http_ok')
    answer = rate(rows, 'usable')
    # A valid evidence hold is a legitimate response, never a failed vote.
    vote = rate([r for r in rows if not r.get('pending')], 'vote')
    # Individual completion must not be penalized by another voter's outage.
    completion = rate(rows, 'valid')
    # Panel outcomes are tracked separately, not attributed to individuals.
    team = [{'ok': s['outcome'] == 'normal_complete'} for s in sessions[-20:]
            if s['outcome'] in ('normal_complete', 'technical_incomplete')]
    panel_completion = rate(team, 'ok')
    speeds = [min(1.0, 30.0 / max(0.001, r['elapsed'])) for r in rows
              if type(r.get('elapsed')) in (int, float) and r['elapsed'] >= 0
              and r.get('valid') is True]
    speed = (sum(speeds) + 2) / (len(speeds) + 4)
    score = 30*attendance + 25*answer + 25*vote + 15*completion + 5*speed
    return {'score': round(score, 4), 'attempts': len(attempted), 'rounds': len(rows),
            'attendance': attendance, 'answer': answer, 'vote': vote,
            'completion': completion, 'panel_completion': panel_completion, 'speed': speed}


def choose_panel(ranked, capacities, providers, rng=None):
    """Two highest-ranked seats, one weighted draw, no replacement."""
    if len(ranked) < 3:
        return None
    rng = rng or random.SystemRandom()
    first = ranked[:2]
    rest = ranked[2:]
    # Prefer candidates without known capacity shortfall, as in old ranking.
    unconstrained = [n for n in rest if capacities[n]['capacity_risk'] != 'constrained']
    rest = unconstrained or rest
    weights = []
    for n in rest:
        s = capacities[n]['reliability']['score'] / 100
        duplicate = providers[first[0]] == providers[first[1]] == providers[n]
        weights.append(max(0.001, s**6) * (0.5 if duplicate else 1.0))
    return first + rng.choices(rest, weights=weights, k=1)


def uniform_roles(panel, rng=None):
    return (rng or random.SystemRandom()).sample(list(panel), len(panel))


class ReliabilityStore:
    """Optional operator-provisioned durable path; one server process only.

    Missing configuration means process-local metrics. No files or directories
    are created outside the explicitly configured path; corrupt state is never
    overwritten. Store only numeric/boolean operational metrics, not prompts.
    """
    def __init__(self, path, eligible):
        self.path = path or None
        self.eligible = set(eligible)
        self.status = 'not_configured' if not path else 'configured'
        self.write_allowed = bool(path)

    def load(self):
        if not self.path:
            return {}, []
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                raw = f.read(256001)
            if len(raw) > 256000:
                raise ValueError('oversize')
            data = json.loads(raw)
            if data.get('version') != 1:
                raise ValueError('version')
            history = data['history']
            sessions = data['sessions']
            if not isinstance(history, dict) or not isinstance(sessions, list):
                raise ValueError('structure')
            if len(sessions) > 100 or any(n not in self.eligible for n in history):
                raise ValueError('bounds')
            for rows in history.values():
                if not isinstance(rows, list) or len(rows) > WINDOW:
                    raise ValueError('history')
                for row in rows:
                    if not isinstance(row, dict) or set(row) != set(BOOL_FIELDS) | {'elapsed', 'tokens'}:
                        raise ValueError('row')
                    if any(row[k] is not None and type(row[k]) is not bool for k in BOOL_FIELDS):
                        raise ValueError('flags')
                    e, t = row['elapsed'], row['tokens']
                    if e is not None and (type(e) not in (int, float) or not math.isfinite(e) or e < 0):
                        raise ValueError('elapsed')
                    if t is not None and (type(t) is not int or t <= 0):
                        raise ValueError('tokens')
            for s in sessions:
                if not isinstance(s, dict) or set(s) != {'members', 'outcome', 'rounds'}:
                    raise ValueError('session')
                m = s['members']
                if (not isinstance(m, list) or len(m) != 3 or len(set(m)) != 3
                        or any(n not in self.eligible for n in m)
                        or s['outcome'] not in ('normal_complete', 'technical_incomplete', 'unresolved')
                        or type(s['rounds']) is not int or not 0 <= s['rounds'] <= 10):
                    raise ValueError('session values')
            self.status = 'loaded'
            return history, sessions
        except FileNotFoundError:
            self.status = 'empty'
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            self.status = 'load_failed_read_only'
            self.write_allowed = False
        return {}, []

    def save(self, history, sessions):
        if not self.write_allowed:
            return False
        tmp = None
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            fd, tmp = tempfile.mkstemp(prefix='.magi-metrics-', dir=directory)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump({'version': 1, 'history': history, 'sessions': sessions}, f, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            self.status = 'saved'
            return True
        except (OSError, ValueError, TypeError):
            self.status = 'save_failed'
            return False
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
