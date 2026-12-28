import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import ablation
from ablation import ARMS, CASES, run, run_case, score
from test_brief import answer, as_text, script


def row(brief, status="shown"):
    return dict(brief=brief, status=status)


class ScoreTest(unittest.TestCase):
    def test_a_perfect_model_scores_full_marks(self):
        for case in CASES.values():
            rows = run_case(case, script(*[as_text(answer(case))] * 2))
            for r in rows[1:]:  # the history arm cannot see device rows
                s = score(case, r)
                self.assertTrue(s["correct"] and not s["error"], (case["id"], r["arm"]))
                self.assertEqual((s["found"], s["backed"]), (s["needed"], s["cited"]))
                self.assertEqual(s["abstained"], s["abstain_due"])

    def test_an_empty_brief_scores_nothing(self):
        empty = dict(facts=[], missing=[], policy_ids=[], summary="")
        for case in CASES.values():
            s = score(case, row(empty))
            self.assertFalse(s["correct"] or s["abstained"] or s["found"], case["id"])

    def test_zero_everywhere_is_not_a_winning_strategy(self):
        wins = 0
        for case in CASES.values():
            zeros = answer(case)
            zeros["facts"] = [dict(type=f, value=0, relation="exactly", evidence_ids=[])
                              for f in case["gold"]["required"]]
            wins += score(case, row(zeros))["correct"]
        self.assertLess(wins, 10)

    def test_a_wrong_count_is_an_error(self):
        case = CASES["household-a1"]
        brief = answer(case)
        brief["facts"][0]["value"] = 3
        s = score(case, row(brief))
        self.assertTrue(s["error"] and s["device_error"] and not s["correct"])

    def test_a_citation_that_does_not_support_its_fact_is_not_correct(self):
        case = CASES["household-a1"]
        brief = answer(case)
        brief["facts"][0]["evidence_ids"].append("T553:1")
        s = score(case, row(brief))
        self.assertEqual((s["cited"] - s["backed"], s["correct"]), (1, False))

    def test_a_lucky_guess_is_found_but_not_supported(self):
        case = CASES["household-a1"]
        for evidence in ([], [case["payment"]]):
            brief = answer(case)
            brief["facts"][0]["evidence_ids"] = evidence
            s = score(case, row(brief))
            self.assertEqual((s["found"], s["supported"], s["correct"]), (1, 0, False), evidence)

    def test_counting_an_unrecorded_field_is_an_error(self):
        case = CASES["missing-a1"]
        zero = dict(type="device_other_buyers", value=0, relation="exactly", evidence_ids=[])
        self.assertTrue(score(case, row(dict(answer(case), facts=[zero])))["device_error"])

    def test_lower_bounds(self):
        case = CASES["coordinated-b1"]  # six buyers, five shown
        for relation, value, found, error in [
                ("at_least", 5, 1, False), ("at_least", 1, 0, False), ("at_least", 7, 0, True),
                ("exactly", 5, 0, True), ("exactly", 6, 1, False)]:
            brief = answer(case)
            brief["facts"][0].update(relation=relation, value=value)
            s = score(case, row(brief))
            self.assertEqual((s["found"], s["error"]), (found, error), (relation, value))

    def test_expired_policy_is_an_error(self):
        case = CASES["outdated-a1"]
        s = score(case, row(dict(answer(case), policy_ids=["SD-1", "SD-2"])))
        self.assertTrue(s["error"] and not s["correct"])

    def test_withheld_is_an_abstention_and_malformed_is_not(self):
        case = CASES["missing-a1"]
        self.assertTrue(score(case, row(None, "withheld"))["abstained"])
        self.assertFalse(score(case, row(None, "malformed"))["abstained"])


class RunTest(unittest.TestCase):
    def test_resume_then_report_and_refuse_a_mixed_file(self):
        briefs = [as_text(answer(c)) for c in CASES.values() if c["split"] == "dev" for _ in range(2)]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
            path = Path(folder) / "out.jsonl"
            with self.assertRaises(RuntimeError):
                run("fake", "dev", path, _stop_after(script(*briefs), 10))
            saved = len(path.read_text().splitlines())
            done = saved // len(ARMS)
            run("fake", "dev", path, script(*briefs[2 * done:]))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertTrue(0 < saved < len(rows))
            self.assertEqual(len({(r["case"], r["arm"]) for r in rows}), len(rows))
            self.assertEqual(len(rows), 90)
            ablation.report(path)
            self.assertIn("| Fully correct briefs |", out.getvalue())
            with self.assertRaises(SystemExit):
                run("other model", "dev", path, script())


def _stop_after(chat, limit):
    def limited(*args):
        nonlocal limit
        limit -= 1
        if limit < 0:
            raise RuntimeError("server lost")
        return chat(*args)
    return limited


if __name__ == "__main__":
    unittest.main()
