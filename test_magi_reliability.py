import json
import os
import random
import tempfile
import unittest
from collections import Counter
from magi_reliability import reliability, choose_panel, uniform_roles, ReliabilityStore


def row(ok=True, pending=False, elapsed=1):
    return dict(attempted=True, http_ok=ok, usable=ok, valid=ok,
                vote=ok and not pending, pending=pending, elapsed=elapsed, tokens=50)


class ReliabilityTests(unittest.TestCase):
    def test_unknown_is_neutral(self):
        self.assertEqual(reliability([], [])['score'], 50)

    def test_high_reliability_wins(self):
        self.assertGreater(reliability([row()]*30, [])['score'],
                           reliability([row(False)]*30, [])['score'])

    def test_pending_not_failed_vote(self):
        base = reliability([row()]*8, [])
        pending = reliability([row()]*8 + [row(pending=True)], [])
        self.assertEqual(base['vote'], pending['vote'])
        self.assertGreaterEqual(pending['score'], base['score'])

    def test_skips_not_communications(self):
        r = dict(row(False), attempted=False)
        self.assertEqual(reliability([r], []), reliability([], []))

    def test_format_and_http_independent(self):
        r = dict(row(), vote=False, valid=False)
        a = reliability([r], [])
        self.assertGreater(a['attendance'], a['vote'])
        self.assertGreater(a['answer'], a['vote'])

    def test_peer_failure_does_not_penalize_valid_member(self):
        rows = [row()]*8
        failed = [{'outcome':'technical_incomplete'}]*8
        self.assertEqual(reliability(rows,failed)['score'],reliability(rows,[])['score'])
        self.assertLess(reliability(rows,failed)['panel_completion'],0.5)

    def test_weighted_selection(self):
        ranked = list('ABCDE')
        caps = {n: {'capacity_risk':'unknown', 'reliability':{'score':s}}
                for n,s in zip(ranked,[99,95,90,50,10])}
        providers = dict.fromkeys(ranked,'one')
        rng = random.Random(41)
        panels = [choose_panel(ranked,caps,providers,rng) for _ in range(3000)]
        self.assertTrue(all(p[:2]==['A','B'] and len(set(p))==3 for p in panels))
        counts = Counter(p[2] for p in panels)
        self.assertGreater(counts['C'], counts['D']*10)
        self.assertGreater(counts['D'], counts['E'])
        caps['C']['capacity_risk']='constrained'
        self.assertTrue(all(choose_panel(ranked,caps,providers,rng)[2]!='C' for _ in range(100)))
        self.assertIsNone(choose_panel(['A','B'],caps,providers,rng))

    def test_provider_diversity_soft(self):
        ranked=list('ABCD')
        caps={n:{'capacity_risk':'unknown','reliability':{'score':80}} for n in ranked}
        providers={'A':'x','B':'x','C':'x','D':'y'}
        rng=random.Random(4)
        counts=Counter(choose_panel(ranked,caps,providers,rng)[2] for _ in range(3000))
        self.assertGreater(counts['D'],counts['C'])
        self.assertGreater(counts['C'],0)

    def test_roles_uniform(self):
        rng=random.Random(88)
        c=Counter(tuple(uniform_roles('ABC',rng)) for _ in range(6000))
        self.assertEqual(len(c),6)
        self.assertTrue(all(850<v<1150 for v in c.values()))

    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'metrics.json')
            s=ReliabilityStore(p,'ABC')
            self.assertEqual(s.load(),({},[]))
            history={'A':[row()]}
            sessions=[{'members':list('ABC'),'outcome':'normal_complete','rounds':1}]
            self.assertTrue(s.save(history,sessions))
            self.assertEqual(ReliabilityStore(p,'ABC').load(),(history,sessions))
            self.assertEqual(os.stat(p).st_mode & 0o777,0o600)

    def test_corrupt_state_is_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'metrics.json')
            with open(p,'w') as f: f.write('broken')
            s=ReliabilityStore(p,'ABC')
            self.assertEqual(s.load(),({},[]))
            self.assertFalse(s.save({},[]))
            with open(p) as f: self.assertEqual(f.read(),'broken')

    def test_no_storage_configured(self):
        s=ReliabilityStore(None,'ABC')
        self.assertEqual(s.load(),({},[]))
        self.assertFalse(s.save({},[]))

if __name__=='__main__':
    unittest.main()
