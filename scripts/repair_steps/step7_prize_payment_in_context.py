#!/usr/bin/env python3
"""Step 7, from the rebalanced tree: ask about payment where the prize is
mentioned.

    python scripts/repair_steps/step7_prize_payment_in_context.py \
        knowledge/mcq_ontology_rebalanced.json knowledge/mcq_ontology_contextual.json

A prize call used to be asked the common "Is the person asked to pay or move
money?" and, separately, "What must the person do to receive the prize?". Now
the payment question comes straight after the reason for the call:

    Why is the caller calling?
      Who rang whom?
      the caller rang
        Why is the caller calling?  (the person has won ... 0)
        Must the person pay anything to receive it?
          yes ... +1.0  -> How would the money be paid?
          no .... -0.3
      the person rang / not stated
        (the same payment question)

Each call takes one answer per question, so the payment question is asked
once whichever branch is taken. The prize subject gets its own copy of
"Who rang whom?" for this; other subjects keep the common one. The prize
subject no longer asks common/payment_asked or prize_cost.
"""
import copy
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
t = json.load(open(src, encoding="utf-8"))
subj = {s["id"]: s for s in t["options"]}
common = {q["id"]: q for q in t["common_questions"]}
log = []
prize = subj["prize_reward"]

# the payment channel question, as the common payment question asks it
pay_yes = next(o for o in common["payment_asked"]["options"] if o["id"] == "yes")
channel = copy.deepcopy(next(f for f in pay_yes["follow_up"] if f["id"] == "payment_channel"))

prize_fee = {
    "id": "prize_fee",
    "prompt": "Must the person pay anything to receive it?",
    "hint": ("Count a fee, a tax, a shipping or delivery charge, or a purchase, "
             "even if it is to be paid after the call."),
    "options": [
        {"id": "yes", "value": 1.0, "text": "Yes", "follow_up": [channel]},
        {"id": "no", "value": -0.3,
         "text": "No: the call says it is free, or the call is shown to its end and no payment is asked for"},
        {"id": "not_mentioned", "value": 0.0, "text": "Not stated"},
    ],
}

origin = copy.deepcopy(common["contact_origin"])
rang = next(o for o in origin["options"] if o["id"] == "caller_rang")
reason = next(f for f in rang["follow_up"] if f["id"] == "caller_reason")
win = next(o for o in reason["options"] if o["id"] == "unexpected_windfall")
log.append("prize_reward/contact_origin/caller_rang/caller_reason/unexpected_windfall "
           "%+.1f -> +0.0: a win alone is not a scam sign; the payment scores" % win["value"])
win["value"] = 0.0
# every answer to "Who rang whom?" is followed by the payment question, after its
# own follow-up (the reason for the call): one branch is taken, so it is asked once
for o in origin["options"]:
    o["follow_up"] = (o.get("follow_up") or []) + [copy.deepcopy(prize_fee)]
    log.append("prize_reward/contact_origin/%s: follow-up prize_fee (yes +1.0 -> "
               "payment_channel, no -0.3), asked after the reason for the call" % o["id"])

prize["questions"] = [q for q in prize["questions"] if q["id"] != "prize_cost"]
prize["questions"].append(origin)
log.append("remove question prize_reward/prize_cost: covered by prize_fee")
prize["ask"] = ["contact_origin" if a == "common/contact_origin" else a
                for a in prize["ask"] if a not in ("common/payment_asked", "prize_cost")]
prize["skip"] = sorted(set((prize.get("skip") or []) + ["common/contact_origin",
                                                         "common/payment_asked"]))
log.append("prize_reward: asks its own contact_origin; skips common/contact_origin and "
           "common/payment_asked")

t["version_note"] = ("Contextual tree: mcq_ontology_rebalanced.json with the prize payment asked "
                     "after the reason for the call (scripts/repair_steps/"
                     "step7_prize_payment_in_context.py).")
json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
open(dst.replace(".json", "_changes.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
print("%d changes -> %s" % (len(log), dst))
