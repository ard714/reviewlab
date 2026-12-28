import copy
import json
import sqlite3
import unittest

from agent import Reply, draft, parse_brief, render, verify
from benchmark import POLICIES, build_cases, in_effect, load
from pilot import SCHEMA
from tools import CaseTools
from verify import LINKS, check, support

CASES = {c["id"]: c for c in build_cases()}


def open_tools(case, graph=True):
    db = load(case)
    unittest.addModuleCleanup(db.close)
    return CaseTools(db, case["payment"], graph)


def tools_for(case, graph=True):
    tools = open_tools(case, graph)
    for name in tools.menu:
        tools.call(name, case["reason"])
    return tools


def answer(case):
    """The brief that a perfect model would write from the tool results."""
    tools, gold, facts = tools_for(case), case["gold"], []
    for name in gold["required"]:
        if name in gold["missing"]:
            continue
        f = gold["facts"][name]
        partial = f["floor"] is not None
        facts.append(dict(type=name, value=f["floor"] if partial else f["value"],
                          relation="at_least" if partial else "exactly",
                          evidence_ids=[i for i in f["evidence"] if i in tools.seen]))
    return dict(policy_ids=[gold["policy"]], facts=facts, summary="Check the listed payments.",
                missing=[m for m in gold["missing"] if m in gold["required"]])


def as_text(brief):
    brief = copy.deepcopy(brief)
    for f in brief["facts"]:
        f["evidence_ids"] = [f"T{i}" for i in f["evidence_ids"]]
    return json.dumps(brief)


def script(*texts, finished=True):
    """A stand-in model that searches the policies and then sends the given replies in order."""
    replies = iter(texts)

    def chat(messages, schema, max_tokens):
        if "query" in schema["properties"]:
            return Reply('{"query": "shared device buyers"}', 10, 5, 1.0, True)
        return Reply(next(replies), 10, 5, 1.0, finished)
    return chat


class ToolTest(unittest.TestCase):
    def test_nothing_outside_the_case_window_is_returned(self):
        for case in CASES.values():
            tools = tools_for(case)
            for i in tools.seen:
                self.assertTrue(case["payment"] - 1400 <= i < case["payment"], case["id"])

    def test_outcomes_and_writes_are_blocked(self):
        tools = tools_for(CASES["coordinated-a1"])
        for sql in ("SELECT fraud FROM outcome", "DELETE FROM pay"):
            with self.assertRaises(sqlite3.DatabaseError):
                tools.db.execute(sql).fetchall()

    def test_policy_search_hides_expired_and_future_versions(self):
        for case in CASES.values():
            tools = open_tools(case)
            found = tools.policy_search("SD-1 SD-2 NS-1 NS-2 shared device new seller review")
            for p in POLICIES:
                if not in_effect(p, tools.day):
                    self.assertNotIn(p["id"], found)

    def test_policy_search_finds_the_policy_from_the_review_reason(self):
        for case in CASES.values():
            tools = open_tools(case)
            self.assertIn(case["gold"]["policy"], tools.policy_search(case["reason"]), case["id"])

    def test_the_tool_says_when_rows_are_left_out(self):
        for case_id, cut in [("coordinated-a5", False), ("coordinated-b1", True)]:  # 5 and 6 rows
            text = open_tools(CASES[case_id]).call("device_paths")
            self.assertEqual((text.count("\nT"), "More linked payments" in text), (5, cut))

    def test_same_seller_column(self):
        for case_id, expected in [("coordinated-a2", ["yes", "yes", "yes", "no"]), ("missing-b2", ["unknown"])]:
            rows = open_tools(CASES[case_id]).call("device_paths").splitlines()[1:]
            self.assertEqual([row.split(",")[3] for row in rows], expected)

    def test_history_arm_has_no_device_tool(self):
        tools = open_tools(CASES["coordinated-a1"], graph=False)
        with self.assertRaises(ValueError):
            tools.call("device_paths")


class CheckTest(unittest.TestCase):
    def problems(self, case_id, **change):
        case = CASES[case_id]
        brief = answer(case)
        fact = change.pop("fact", None)
        brief.update(change)
        if fact:
            brief["facts"][0].update(fact)
        return " ".join(check(brief, tools_for(case)))

    def test_every_correct_answer_passes(self):
        for case in CASES.values():
            self.assertEqual(check(answer(case), tools_for(case)), [], case["id"])

    def test_support_matches_the_expected_evidence(self):
        for case in CASES.values():
            db = open_tools(case).db
            for fact in LINKS:
                if fact in case["gold"]["facts"]:
                    self.assertEqual(sorted(support(db, case["payment"], fact)),
                                     case["gold"]["facts"][fact]["evidence"], (case["id"], fact))

    def test_the_example_in_the_project_brief(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(SCHEMA)
        # Day 7 of the pilot fixture, moved to day 67 so that SD-2 applies.
        db.executemany("INSERT INTO pay VALUES(?,?,?,?,?)", [
            (12000 + i, *row) for i, row in [
                (0, (8, 1, 2, 120)), (1401, (3, 1, 2, 300)), (1402, (3, 1, 2, 500)),
                (1403, (6, 4, 2, 120)), (1404, (5, 1, 2, 180)), (1405, (5, 1, 2, 190))]])
        tools = CaseTools(db, 13405)
        tools.call("device_paths")
        brief = dict(
            policy_ids=["SD-2"], missing=[],
            facts=[dict(type="device_other_buyers", value=2, relation="exactly",
                        evidence_ids=[13401, 13402, 13403]),
                   dict(type="device_other_buyers_same_seller", value=1, relation="exactly",
                        evidence_ids=[13401, 13402])],
            summary="Two other buyers used device D2 in the prior week (T13401, T13402, T13403). "
                    "One also paid seller S1. Check for household use before escalating.")
        self.assertEqual(check(brief, tools), [])
        brief["facts"][0]["value"] = 3  # counts payments instead of buyers
        self.assertIn("does not match", check(brief, tools)[0])

    def test_wrong_counts_and_evidence(self):
        case = CASES["household-a1"]
        rows = answer(case)["facts"][0]["evidence_ids"]
        self.assertIn("does not match", self.problems("household-a1", fact=dict(value=3)))
        self.assertIn("no tool returned", self.problems(
            "household-a1", fact=dict(evidence_ids=[*rows, 1])))
        self.assertIn("no tool returned", self.problems(
            "household-a1", fact=dict(evidence_ids=[*rows, "D5"])))
        own = case["gold"]["facts"]["buyer_prior_payments"]["evidence"]
        self.assertIn("should not be counted", self.problems(
            "household-a1", fact=dict(evidence_ids=rows + own)))
        self.assertIn("left out", self.problems(
            "coordinated-a1", fact=dict(evidence_ids=[], value=0)))
        self.assertIn("more than once", self.problems(
            "household-a1", facts=answer(case)["facts"] * 2))

    def test_truncated_results_support_only_a_lower_bound(self):
        self.assertIn("use at_least", self.problems("coordinated-b1", fact=dict(relation="exactly")))
        self.assertIn("use exactly", self.problems("coordinated-a1", fact=dict(relation="at_least")))

    def test_missing_fields_cannot_be_counted_or_faked(self):
        zero = [dict(type="device_other_buyers", value=0, relation="exactly", evidence_ids=[])]
        self.assertIn("not recorded", self.problems("missing-a1", facts=zero, missing=[]))
        self.assertIn("is not missing", self.problems(
            "coordinated-a1", facts=[], missing=["device_other_buyers"]))
        self.assertIn("requires this count", self.problems("coordinated-a1", facts=[]))
        self.assertIn("report the counts", self.problems("coordinated-a1", facts=[], policy_ids=["HH-1"]))

    def test_a_count_needs_the_tool_that_shows_it(self):
        case = CASES["new_seller-b1"]  # the true count is 0, so a guess would be right
        tools = open_tools(case)
        self.assertIn("no tool result covers this", " ".join(check(answer(case), tools)))
        tools.call("payment_history")
        self.assertEqual(check(answer(case), tools), [])

    def test_policy_dates(self):
        self.assertIn("SD-1 is not in effect", self.problems("outdated-a1", policy_ids=["SD-1"]))
        self.assertIn("SD-2 is not in effect", self.problems("outdated-b1", policy_ids=["SD-2"]))
        self.assertIn("cite the policy", self.problems("outdated-a1", policy_ids=[]))

    def test_summary(self):
        for text, expected in [
                ("9 other buyers used it.", "only numbers"), ("Nine buyers used it.", "only numbers"),
                ("This payment is approved.", "decision"), ("Looks fraudulent.", "decision"),
                ("See T1.", "no tool returned"), ("7 other buyers used it.", "only numbers")]:
            self.assertIn(expected, self.problems("coordinated-a1", summary=text), text)
        self.assertEqual("", self.problems(
            "coordinated-a1", summary="Three other buyers used it in the prior 7 days."))


class AgentTest(unittest.TestCase):
    def test_arms_differ_only_in_device_evidence(self):
        for case in CASES.values():
            history, graph = (draft(case, arm, script(as_text(answer(case)))) for arm in (False, True))
            for run in (history, graph):
                self.addCleanup(run.tools.db.close)
            self.assertEqual(graph.tools.called - history.tools.called, {"device_paths"})
            self.assertEqual(history.messages[:3], graph.messages[:3])
            self.assertIn("payment_history", history.tools.called)

    def setUp(self):
        self.case = CASES["household-a1"]
        self.good = answer(self.case)
        self.bad = copy.deepcopy(self.good)
        self.bad["facts"][0]["value"] = 3

    def draft(self, case, chat):
        run = draft(case, True, chat)
        self.addCleanup(run.tools.db.close)
        return run

    def test_good_draft_needs_no_repair(self):
        chat = script(as_text(self.good))
        run = verify(self.draft(self.case, chat), chat)
        self.assertEqual((run.status, run.brief, len(run.calls)), ("shown", self.good, 2))

    def test_one_repair(self):
        chat = script(as_text(self.bad), as_text(self.good))
        first = self.draft(self.case, chat)
        run = verify(first, chat)
        self.assertEqual((run.status, run.brief, len(run.calls)), ("shown", self.good, 3))
        self.assertEqual((first.brief, len(first.calls)), (self.bad, 2))

    def test_second_failure_is_withheld(self):
        chat = script(as_text(self.bad), as_text(self.bad), as_text(self.good))
        run = verify(self.draft(self.case, chat), chat)
        self.assertEqual((run.status, run.brief, len(run.calls)), ("withheld", None, 3))
        self.assertIn("No brief", render(run))

    def test_repair_message_does_not_reveal_the_count(self):
        chat = script(as_text(self.bad), as_text(self.good))
        run = verify(self.draft(self.case, chat), chat)
        self.assertIn("does not match the number of different buyers", run.messages[-2]["content"])
        self.assertNotRegex(run.messages[-2]["content"].split("Read the tool")[0], r"\d")

    def test_a_policy_cited_with_its_title_is_still_that_policy(self):
        for cited in ("SD-1 Shared device review", "SD-1: Shared device review"):
            text = as_text(dict(self.good, policy_ids=[cited]))
            self.assertEqual(parse_brief(text)["policy_ids"], ["SD-1"])
        self.assertEqual(parse_brief(as_text(dict(self.good, policy_ids=["the SD-1"])))["policy_ids"],
                         ["the SD-1"])

    def test_unusable_replies_are_counted(self):
        for chat in (script("not json"), script("{}"), script(as_text(self.good), finished=False)):
            run = self.draft(self.case, chat)
            self.assertEqual((run.status, run.brief), ("malformed", None))
            self.assertTrue(run.calls[-1]["failed"])

    def test_model_never_sees_answers_or_later_payments(self):
        for case in CASES.values():
            chat = script(as_text(answer(case)))
            prompt = " ".join(m["content"] for m in self.draft(case, chat).messages if m["role"] == "user")
            self.assertNotIn(case["id"], prompt)
            for row in case["rows"]:
                if not case["payment"] - 1400 <= row[0] <= case["payment"]:
                    self.assertNotIn(f"T{row[0]}", prompt)


if __name__ == "__main__":
    unittest.main()
