#!/usr/bin/env python3
"""Step 8, from the contextual tree: one payment question for investment calls.

    python scripts/repair_steps/step8_investment_payment.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json

"Where would the money go?" asked the same fact as the payment question's
"an account the caller gives" (+1.0 twice), and "What is the money for?" had
no answer for investing. Investment calls now have their own payment
question, with no purpose question (the money is for investing), and a
channel answer for a website, app or wallet the caller provides:

    Is the person asked to send money?
      yes  -> How would the money be sent?
                a website, an app, or a wallet the caller provides ... +1.0
                gift cards / crypto / cash ........................... +1.0
                bank transfer -> what kind of account? ............... (as before)
                ...
                not stated ........................................... 0
      no ............................................................. -0.3
      not stated ..................................................... 0

The subject skips common/payment_asked and no longer asks where_invested.
"""
import copy
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
t = json.load(open(src, encoding="utf-8"))
inv = next(s for s in t["options"] if s["id"] == "investment")
common = {q["id"]: q for q in t["common_questions"]}
log = []

pay = common["payment_asked"]
channel = copy.deepcopy(next(f for f in next(o for o in pay["options"] if o["id"] == "yes")["follow_up"]
                             if f["id"] == "payment_channel"))
channel["prompt"] = "How would the money be sent?"
channel["hint"] = ("Choose by how the money leaves the person. A trading website, an app, or a "
                   "wallet the caller provides, sets up, or links to is its own answer. Any other "
                   "bank transfer is the bank transfer answer; the next question asks what kind "
                   "of account it is.")
i = next(n for n, o in enumerate(channel["options"]) if o["id"] == "bank_transfer")
channel["options"].insert(i, {"id": "caller_platform", "value": 1.0,
                              "text": "A website, an app, or a wallet the caller provides"})

invest_payment = {
    "id": "invest_payment",
    "prompt": "Is the person asked to send money?",
    "hint": ("Count money to invest, to deposit, or to top up an account, even if it is to "
             "be sent after the call. A short or cut-off call is Not stated."),
    "options": [
        {"id": "yes", "value": 0.0, "text": "Yes", "follow_up": [channel]},
        {"id": "no", "value": -0.3,
         "text": "No: the call is shown to its end, and no money is asked for"},
        {"id": "not_mentioned", "value": 0.0, "text": "Not stated"},
    ],
}

inv["questions"] = [q for q in inv["questions"] if q["id"] != "where_invested"] + [invest_payment]
inv["ask"] = ["invest_payment" if a == "common/payment_asked" else a
              for a in inv["ask"] if a != "where_invested"]
inv["skip"] = sorted(set((inv.get("skip") or []) + ["common/payment_asked"]))
log += ["remove question investment/where_invested: the caller's platform is a payment channel "
        "answer; the caller's account is account_type/caller_account",
        "add question investment/invest_payment (yes -> payment_channel with caller_platform "
        "+1.0; no -0.3); no purpose question",
        "investment: skips common/payment_asked"]

json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
with open(dst.replace(".json", "_changes.txt"), "a", encoding="utf-8") as f:
    f.write("\n".join(log) + "\n")
print("%d changes -> %s" % (len(log), dst))
