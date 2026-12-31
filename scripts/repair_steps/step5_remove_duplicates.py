#!/usr/bin/env python3
"""Step 5, from the final tree: remove duplicate scoring.

    python scripts/repair_steps/step5_remove_duplicates.py \
        knowledge/mcq_ontology_final.json knowledge/mcq_ontology_dedup.json

Rule: each fact in a call earns its points in one place only. The common
questions are asked on every call, so they keep the points; a subject question
or option that scores a fact a common question already scores is removed.

  - A subject question whose every scoring option repeats a common question
    is removed.
  - A subject option that repeats a common question stays as an answer (so the
    question can still be answered) but scores 0, and loses any follow-up
    questions that repeat common ones.

Every change is written to <dst>_changes.txt.
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
t = json.load(open(src, encoding="utf-8"))
subj = {s["id"]: s for s in t["options"]}
log = []


def q_of(sid, qid):
    for q in subj[sid].get("questions") or []:
        if q["id"] == qid:
            return q
    raise KeyError((sid, qid))


def drop_question(sid, qid, why):
    qs = subj[sid]["questions"]
    n = len(qs)
    subj[sid]["questions"] = [q for q in qs if q["id"] != qid]
    assert len(subj[sid]["questions"]) == n - 1, (sid, qid)
    if subj[sid].get("ask"):
        subj[sid]["ask"] = [a for a in subj[sid]["ask"] if a != qid]
    log.append("remove question %s/%s: %s" % (sid, qid, why))


def zero(sid, qid, oid, why, drop_follow_up=False):
    q = q_of(sid, qid)
    o = next(o for o in q["options"] if o["id"] == oid)
    old = o["value"]
    o["value"] = 0.0
    msg = "zero %s/%s/%s (was %+.1f): %s" % (sid, qid, oid, old, why)
    if drop_follow_up and o.get("follow_up"):
        msg += "; follow-ups %s removed" % ",".join(f["id"] for f in o["follow_up"])
        o["follow_up"] = []
    log.append(msg)


def zero_follow(sid, qid, oid, fqid, foid, why):
    q = q_of(sid, qid)
    o = next(o for o in q["options"] if o["id"] == oid)
    f = next(f for f in o["follow_up"] if f["id"] == fqid)
    fo = next(x for x in f["options"] if x["id"] == foid)
    old = fo["value"]
    fo["value"] = 0.0
    log.append("zero %s/%s/%s/%s/%s (was %+.1f): %s" % (sid, qid, oid, fqid, foid, old, why))


PAY = "counted in common/payment_asked"

# bank: money movement repeats the payment question
drop_question("bank_account", "money_movement",
              "safe account = payment_asked/bank_transfer/caller_account + keep_safe; "
              "move between own = own_accounts; nothing moves = no_payment")

# Note: government, delivery and insurance_health do not ask common/payment_asked
# (their "ask" lists leave it out); requested_action/pay_or_move is their only
# payment question, so it is not a duplicate and is kept.

# government
drop_question("government", "claim",
              "id misused = sensitive_details/id_purpose; warrant or case = pressure/threat_now; "
              "money owed + person knew = caller_reason/caller_raised_problem/person_knew; "
              "grant = caller_reason/unexpected_windfall; letter follow-up = known_earlier_contact")

# delivery
zero("delivery", "parcel_expected", "expected",
     "counted in caller_reason/known_earlier_contact (person confirms they ordered it)")
zero_follow("delivery", "parcel_expected", "unexpected", "after_unexpected", "still_wants",
            "a fee, card or bank details, personal details: counted in payment_asked and sensitive_details")

# order and refund
zero("order_refund", "claim", "unrecognised_order",
     "counted in caller_reason/caller_raised_problem (a charge the person did not know about)")
zero("order_refund", "claim", "order_update", "counted in caller_reason/routine_notice")
zero_follow("order_refund", "claim", "refund_owed", "refund_route", "needs_details_or_access",
            "card or bank details, or connecting to the computer: counted in sensitive_details and remote_access")
zero("order_refund", "resolution", "through_caller",
     "giving details, pressing a key, connecting, sending money back: counted in "
     "sensitive_details, remote_access and payment_asked")
zero("order_refund", "resolution", "nothing_needed", "counted in payment_asked/no_payment")

# billing
zero("billing_subscription", "claim", "unknown_renewal",
     "counted in caller_reason/caller_raised_problem (a charge)")
zero_follow("billing_subscription", "claim", "unknown_renewal", "cancel_route", "via_caller_only",
            "remote access, card or bank details, a number the caller gives: counted in "
            "remote_access, sensitive_details and verification")

# utility
zero("utility", "claim", "cut_off_today", "counted in pressure/threat_now (service cut off)")
zero("utility", "claim", "rebate_or_refund", "counted in caller_reason/unexpected_windfall (owed money)")
zero("utility", "claim", "meter_or_visit", "counted in caller_reason/routine_notice (appointment)")
zero_follow("utility", "claim", "overdue_with_notices", "bill_confirmed", "person_confirms",
            "counted in caller_reason/caller_raised_problem/person_knew/knew")

# prize
drop_question("prize_reward", "entered",
              "never entered = caller_reason/unexpected_windfall; entered = known_earlier_contact")
# prize: the fee before a prize is asked only in prize_cost/pay_first
zero("prize_reward", "prize_cost", "buy_or_subscribe", "counted in payment_purpose/caller_service")
zero("prize_reward", "prize_cost", "give_details", "counted in sensitive_details")
pc = q_of("prize_reward", "prize_cost")
pc["options"] = [o for o in pc["options"] if o["id"] != "nothing_to_pay"]
log.append("remove option prize_reward/prize_cost/nothing_to_pay (was -0.8): counted in payment_asked/no_payment")

# insurance and health
zero("insurance_health", "claim", "free_item_or_card",
     "counted in sensitive_details/id_purpose/new_card_or_benefit")
zero_follow("insurance_health", "claim", "existing_policy", "policy_confirmed", "person_confirms",
            "counted in caller_reason/known_earlier_contact and person_knew")

# loan: the fee before a loan is asked only in the loan subject (a loan call is
# asked the loan questions), so the common release-fee option no longer names a loan
zero("loan_debt", "upfront_payment", "repay_to_caller",
     "counted in payment_asked/bank_transfer/account_type/caller_account")
zero("loan_debt", "upfront_payment", "no_fee", "counted in payment_asked/no_payment")

# investment
# investment: the fee before money is released is asked only in withdrawal/fee_to_withdraw

# technical support
drop_question("tech_support", "fix_cost",
              "pay to remove a threat = payment_purpose/caller_service; covered or invoiced = "
              "payment_channel/existing_method and agreed_purchase")

# sales
drop_question("sales_offer", "payment_terms",
              "pay upfront = payment_asked; no payment yet = no_payment; after agreement = "
              "payment_channel/existing_method")

# default subject
zero("other", "problem_to_fix_now", "must_act_now",
     "counted in caller_reason/caller_raised_problem and pressure")

# common: card purpose repeated the payment purpose for a fee or a fine
cq = next(q for q in t["common_questions"] if q["id"] == "sensitive_details")
fb = next(o for o in cq["options"] if o["id"] == "full_card_or_bank")
cp = fb["follow_up"][0]
o = next(o for o in cp["options"] if o["id"] == "to_fix_or_unblock")
o["text"] = ("To fix, unblock, or protect an account, or to cancel or stop a charge or a "
             "subscription (a fee or a fine is asked about in the payment question)")
log.append("text common/sensitive_details/full_card_or_bank/card_purpose/to_fix_or_unblock: "
           "'to pay a fee or a fine' removed, counted in payment_asked/payment_purpose")

# refund: a fee before a refund is paid gets its own answer in the refund subject
rr = next(f for o in q_of("order_refund", "claim")["options"] if o["id"] == "refund_owed"
          for f in o["follow_up"] if f["id"] == "refund_route")
rr["options"].insert(1, {"id": "fee_first", "value": 1.0,
                         "text": "Only after the person pays a fee, a tax, or a charge first"})
log.append("add order_refund/claim/refund_owed/refund_route/fee_first (+1.0): a fee before a "
           "refund is paid, asked in the refund subject")

# common release fee: a fee before a prize, refund, loan or investment is now asked in
# that subject (one subject per call), so the common option keeps only the parcel
pq = next(q for q in t["common_questions"] if q["id"] == "payment_asked")
pp = next(f for o in pq["options"] for f in (o.get("follow_up") or []) if f["id"] == "payment_purpose")
rf = next(o for o in pp["options"] if o["id"] == "release_fee")
assert rf["text"] == "A fee, tax, or charge before a prize, refund, loan, parcel, or investment is released", rf["text"]
rf["text"] = "A fee, tax, or charge before a parcel is released"
log.append("text common/payment_asked/payment_purpose/release_fee: prize, refund, loan and "
           "investment removed; each is asked in its own subject (prize_cost/pay_first, "
           "refund_route/fee_first, upfront_payment/fee_first, withdrawal/fee_to_withdraw)")

t["version_note"] = ("Dedup tree: mcq_ontology_final.json with duplicate scoring removed by "
                     "scripts/repair_steps/step5_remove_duplicates.py.")
json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
open(dst.replace(".json", "_changes.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
print("%d changes -> %s" % (len(log), dst))
