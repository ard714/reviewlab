"""Check every claim in a brief against the records. Uses no benchmark answers and no model."""
import re

from benchmark import FACTS, POLICIES, WINDOW, in_effect

LINKS = {
    "buyer_prior_payments": "p.buyer=q.buyer",
    "buyer_seller_prior_payments": "p.buyer=q.buyer AND p.seller=q.seller",
    "device_other_buyers": "p.device=q.device AND p.buyer<>q.buyer",
    "device_other_buyers_same_seller": "p.device=q.device AND p.buyer<>q.buyer AND p.seller=q.seller",
}
VERDICT = re.compile(r"\b(approv|declin|reject|fraud|legitimate|innocent|safe)\w*", re.I)
WORDS = dict(zip("two three four five six seven eight nine ten".split(), range(2, 11)))


def support(db, payment, fact):
    """Map each supporting payment in the full window to the thing counted: itself, or its buyer."""
    rows = db.execute(
        f"SELECT p.id,p.buyer FROM pay p JOIN pay q ON {LINKS[fact]} "
        "WHERE q.id=? AND p.id>=q.id-? AND p.id<q.id", (payment, WINDOW))
    return {i: buyer if fact.startswith("device") else i for i, buyer in rows}


def unrecorded(tools, fact):
    """Name the missing field that makes this count impossible, if there is one."""
    return next((f for f in ("device", "seller") if f in fact and getattr(tools, f) is None), None)


def looked_up(tools, fact):
    return ("device_paths" if fact.startswith("device") else "payment_history") in tools.called


def check_fact(claim, tools):
    fact, value, cited = claim["type"], claim["value"], set(claim["evidence_ids"])
    field = unrecorded(tools, fact)
    if field:
        return f"the {field} is not recorded, so this belongs in missing"
    if not looked_up(tools, fact):
        return "no tool result covers this, so it belongs in missing"
    if cited - tools.seen:
        return f"no tool returned {_ids(cited - tools.seen)}"
    records = support(tools.db, tools.payment, fact)
    if cited - records.keys():
        return f"{_ids(cited - records.keys())} should not be counted"
    if len({records[i] for i in cited}) != value:
        unit = "different buyers" if fact.startswith("device") else "payments"
        return f"the value does not match the number of {unit} in evidence_ids"
    cut = tools.truncated and fact.startswith("device")
    if claim["relation"] == "at_least":
        return None if cut else "every matching payment was shown, so use exactly"
    if value != len(set(records.values())):
        return "more linked payments exist, so use at_least" if cut else "some payments were left out"
    return None


def check(brief, tools):
    """Return the problems found. They say what is wrong without giving the right count."""
    claims, missing = brief["facts"], brief["missing"]
    claimed = [c["type"] for c in claims]
    problems = [f"{c['type']}: {p}." for c in claims if (p := check_fact(c, tools))]
    problems += [f"{f}: claimed more than once." for f in FACTS if claimed.count(f) > 1]
    for fact in missing:
        if looked_up(tools, fact) and not unrecorded(tools, fact):
            problems.append(f"{fact}: the tool results establish this, so it is not missing.")

    if not claims and not missing:
        problems.append("facts: report the counts that the policy asks for.")
    policies = {p["id"]: p for p in POLICIES if in_effect(p, tools.day)}
    if not brief["policy_ids"]:
        problems.append("policy_ids: cite the policy that applies.")
    for pid in brief["policy_ids"]:
        if pid not in policies:
            problems.append(f"policy_ids: {pid} is not in effect on this date.")
            continue
        problems += [f"{f}: {pid} requires this count." for f in policies[pid]["facts"]
                     if f not in claimed and f not in missing]
    return problems + check_summary(brief, tools)


def check_summary(brief, tools):
    # shortcut: this catches wrong numbers, IDs and verdicts, not other false prose. Use an
    # entailment check if summaries grow beyond two sentences. "One" is skipped as often a pronoun.
    text, problems = brief["summary"], []
    if VERDICT.search(text):
        problems.append("summary: leave the decision to the reviewer.")
    strangers = {int(i) for i in re.findall(r"\bT(\d+)", text)} - tools.seen - {tools.payment}
    if strangers:
        problems.append(f"summary: no tool returned {_ids(strangers)}.")
    text = re.sub(r"\b[TBSD]\d+|\b[A-Z]{2}-\d+|\b(7|seven)[- ]days?\b", "", text, flags=re.I)
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}
    numbers |= {WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in WORDS}
    if numbers - {c["value"] for c in brief["facts"]} - {tools.cents / 100}:
        problems.append("summary: use only numbers that appear in facts.")
    return problems


def _ids(ids):
    return ", ".join(sorted(f"T{i}" if isinstance(i, int) else i for i in ids))
