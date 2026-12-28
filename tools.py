"""Read-only evidence tools, each fixed to one payment and its timestamp."""
import math
import re
import sqlite3
from collections import Counter

from benchmark import POLICIES, SHOWN, WINDOW, in_effect
from pilot import SLOTS, evidence


def tag(kind, value):
    return "not recorded" if value is None else f"{kind}{value}"


def terms(text):
    """Split into words without common endings, so that "sharing" finds "shared"."""
    return [re.sub(r"(?<=\w{3})(ing|ed|es|s|e)$", "", w) for w in re.findall(r"[a-z]+|\d+", text.lower())]


def bm25(query, docs, k1=1.5, b=0.75):
    words = [Counter(terms(doc)) for doc in docs]
    mean = sum(w.total() for w in words) / len(words)
    scores = [0.0] * len(docs)
    for term in set(terms(query)):
        df = sum(term in w for w in words)
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, w in enumerate(words):
            scores[i] += idf * w[term] * (k1 + 1) / (w[term] + k1 * (1 - b + b * w.total() / mean))
    return scores


def _deny_outcomes(action, table, *_):
    return sqlite3.SQLITE_DENY if table == "outcome" else sqlite3.SQLITE_OK


class CaseTools:
    """The model supplies only a policy query. It cannot name a case, a buyer or a time."""

    def __init__(self, db, payment, graph=True):
        db.execute("PRAGMA query_only=ON")
        db.set_authorizer(_deny_outcomes)
        self.db, self.payment, self.day = db, payment, payment // SLOTS
        self.buyer, self.seller, self.device, self.cents = db.execute(
            "SELECT buyer,seller,device,cents FROM pay WHERE id=?", (payment,)).fetchone()
        self.menu = ["payment_history", *["device_paths"] * graph, "policy_search"]
        self.called = set()
        self.seen = set()  # payment IDs shown to the model
        self.truncated = False

    def call(self, name, query=""):
        if name not in self.menu:
            raise ValueError(f"unknown tool {name}")
        self.called.add(name)
        return self.policy_search(query) if name == "policy_search" else getattr(self, name)()

    def payment_history(self):
        return self._table([row[0] for row in self.db.execute(
            "SELECT id FROM pay WHERE buyer=? AND id>=? AND id<? ORDER BY id DESC",
            (self.buyer, self.payment - WINDOW, self.payment))])

    def device_paths(self):
        if self.device is None:
            return "The device is not recorded, so linked payments cannot be found."
        ids = evidence(self.db, self.payment, SHOWN + 1)
        self.truncated = len(ids) > SHOWN
        more = "\nMore linked payments exist than are shown." if self.truncated else ""
        return self._table(ids[:SHOWN]) + more

    def policy_search(self, query):
        current = [p for p in POLICIES if in_effect(p, self.day)]
        docs = [f"{p['id']} {p['title']}: {p['text']}" for p in current]
        ranked = sorted(zip(bm25(query, docs), docs), key=lambda pair: -pair[0])
        return "\n".join(doc for score, doc in ranked[:3] if score > 0) or "No policy matched."

    def _table(self, ids):
        self.seen.update(ids)
        rows = []
        for i in ids:
            buyer, seller, device, cents = self.db.execute(
                "SELECT buyer,seller,device,cents FROM pay WHERE id=?", (i,)).fetchone()
            same = "unknown" if self.seller is None else "yes" if seller == self.seller else "no"
            rows.append(",".join([f"T{i}", tag("B", buyer), tag("S", seller), same, tag("D", device),
                                  f"{cents / 100:.2f}"]))
        return "\n".join(["payment,buyer,seller,same_seller,device,amount", *rows]) if rows else "No payments."
