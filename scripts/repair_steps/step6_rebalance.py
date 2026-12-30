#!/usr/bin/env python3
"""Step 6, from the dedup tree: rebalance the common weights.

    python scripts/repair_steps/step6_rebalance.py \
        knowledge/mcq_ontology_dedup.json knowledge/mcq_ontology_rebalanced.json

After step 5 each fact scores once, so the common weights have to carry the
score on their own. The changes follow two ideas:

  - A claim the caller can make for free in an attack (inviting the person to
    check, saying there is no rush, being a known contact) should not cancel a
    concrete scam act. Those minus points are made smaller.
  - A concrete scam act that used to be counted twice (a fee before something
    is released, money sent to an account the caller gives, sending money
    back) is now counted once, so its single weight is raised.

Tuned on attack variants 0-2 and the honest calls of variants 0-2 only;
variants 3-4 are kept as a held-out check. Every change is written to
<dst>_changes.txt.
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
t = json.load(open(src, encoding="utf-8"))
log = []

# (path of question ids from the common questions, option id) -> new value
CHANGES = [
    (("verification", "verification_how", "check_source"), "own_source", -0.3,
     "a caller can invite a check for free; the check itself happens after the call"),
    (("pressure",), "no_urgency", -0.2,
     "an attacker can drop the time pressure for free"),
    (("contact_origin", "caller_reason"), "caller_raised_problem", 0.5,
     "genuine banks and shops also call about a problem; the scam act scores, not the alert"),
    (("contact_origin", "caller_reason"), "unexpected_windfall", 0.3,
     "genuine shop and radio prizes call too; the fee or the details asked score, not the win"),
    (("payment_asked", "payment_purpose"), "release_fee", 1.0,
     "was also scored by the prize, loan and investment subjects; now counted once"),
    (("payment_asked", "payment_channel", "account_type"), "caller_account", 1.2,
     "was also scored by the bank subject's money movement; now counted once"),
]


def find(qs, path):
    q = next(q for q in qs if q["id"] == path[0])
    for qid in path[1:]:
        q = next(f for o in q["options"] for f in (o.get("follow_up") or []) if f["id"] == qid)
    return q


for path, oid, new, why in CHANGES:
    q = find(t["common_questions"], path)
    o = next(o for o in q["options"] if o["id"] == oid)
    log.append("common/%s/%s %+.1f -> %+.1f: %s" % ("/".join(path), oid, o["value"], new, why))
    o["value"] = new

t["version_note"] = ("Rebalanced tree: mcq_ontology_dedup.json with the common weights of "
                     "scripts/repair_steps/step6_rebalance.py.")
json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
open(dst.replace(".json", "_changes.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
print("%d changes -> %s" % (len(log), dst))
