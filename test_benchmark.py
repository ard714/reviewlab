import hashlib
import json
import unittest
from collections import Counter
from contextlib import closing

from benchmark import FACTS, POLICIES, build_cases, in_effect, load
from pilot import SLOTS, features

# Changing a case or a policy invalidates every saved result. Update this only with a full rerun.
LOCK = "9824bc7bed622e1b"


class BenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = build_cases()

    def test_locked(self):
        data = json.dumps([POLICIES, self.cases]).encode()
        self.assertEqual(hashlib.sha256(data).hexdigest()[:16], LOCK)

    def test_shape(self):
        self.assertEqual(len(POLICIES), 12)
        self.assertEqual(len({c["id"] for c in self.cases}), 60)
        self.assertEqual(set(Counter(c["family"] for c in self.cases).values()), {10})
        self.assertEqual(Counter(c["split"] for c in self.cases), {"dev": 30, "heldout": 30})

    def test_answers_match_the_pilot_query(self):
        """The spec letters and the pilot's SQL are two separate derivations of every count."""
        for case in self.cases:
            with closing(load(case)) as db:
                counts = dict(zip(FACTS, features(db, case["payment"])[1:]))
            for fact, gold in case["gold"]["facts"].items():
                with self.subTest(case=case["id"], fact=fact):
                    self.assertEqual(counts[fact], gold["value"])

    def test_one_version_of_each_policy_applies(self):
        for case in self.cases:
            current = [p for p in POLICIES if in_effect(p, case["payment"] // SLOTS)]
            self.assertEqual(len(current), 6)
            self.assertEqual(len({p["topic"] for p in current}), 6)
            self.assertIn(case["gold"]["policy"], [p["id"] for p in current])

    def test_no_constant_answer_wins(self):
        for fact in FACTS:
            values = Counter(c["gold"]["facts"][fact]["value"] for c in self.cases
                             if fact in c["gold"]["required"] and fact in c["gold"]["facts"])
            self.assertLess(max(values.values()) / values.total(), 0.6, (fact, values))


if __name__ == "__main__":
    unittest.main()
