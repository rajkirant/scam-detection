"""Step 22: the rules applied to the whole tree.

The tree was read question by question against the rules in the paper. This
step fixes what still broke one.

No overlapping questions:
  - loan_debt asked about payment twice (upfront_payment and pay_asked). The
    loan question keeps it: no_fee -0.3 and repay_to_caller +1.0 get back the
    values that had been moved to pay_asked, which is removed there
  - utility and insurance_health asked twice whether the person confirms the
    bill or the policy. The topic's own question keeps it, -0.5
  - insurance_health: a quote was scored as the subject (-0.3) and as the
    action (-0.5). The action keeps it
  - order_refund: a refund owed asked how it is paid and how it is sorted out.
    How it is paid is kept
  - wrong_number: asks_details repeated the details question
  - expected_call is about the call only, not about knowing an order or a bill
  - device_steps options no longer repeat "no access", which remote_access asks
One thing per option:
  - investment account_type: a new account in the person's name is its own answer
A shared condition is its own question:
  - caller_reason options no longer say that the person did not ask, know, or
    apply, which expected_call asks
Each topic keeps its own fee:
  - payment_purpose release_fee stays only in delivery (+1.0, a parcel);
    government has a fee before a grant or a benefit (+1.0)
Hints left from removed options are corrected.

    python scripts/repair_steps/step22_apply_rules_everywhere.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

REASONS = {
    "caller_noticed_problem": "To fix a problem the caller says the person is having with a device, an account, or a service, such as playback, internet, or a slow computer",
    "caller_raised_problem": "To say something is wrong, such as a virus, a charge, a debt, a legal case, or a suspended account",
    "windfall": "To say the person has won, been selected, or is owed money",
    "paid_work": "To offer paid work or a paid task",
    "caller_offer": "To offer a product, a service, or a deal",
}
STALE_REASON = (" The follow-up option needs the person, not only the caller, to "
                "say they did or arranged it.")
EXPECTED_HINT = ("Choose Yes only when the person says, in their own words, that "
                 "they arranged the call, asked to be called back, or contacted "
                 "the organisation first, such as with a form, an application, or "
                 "a complaint. The caller saying so is not enough. Knowing about "
                 "an order, a bill, or a policy is not expecting the call.")
DEVICE = {
    "offer_restart_reset": "The caller offers to talk the person through restarting or resetting a device or an app",
    "guided_self_fix": "The person changes a setting they can see and control",
}
RECORDED = {
    "press_key": "Press a key to speak to someone",
    "call_number": "Call a number",
    "recording_info_only": "Nothing: it only gives information, such as a reminder or a delivery time",
}


def walk(qs):
    for q in qs:
        yield q
        for o in q["options"]:
            yield from walk(o.get("follow_up") or [])


def opt(q, oid):
    return next(o for o in q["options"] if o["id"] == oid)


def find(s, qid):
    return next(q for q in walk(s["questions"]) if q["id"] == qid)


def drop_q(s, qid):
    assert any(q["id"] == qid for q in s["questions"])
    s["questions"] = [q for q in s["questions"] if q["id"] != qid]
    s["ask"] = [i for i in s["ask"] if i != qid]


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    T = {s["id"]: s for s in t["options"]}
    log = []

    # one payment question in the loan topic
    drop_q(T["loan_debt"], "pay_asked")
    up = find(T["loan_debt"], "upfront_payment")
    opt(up, "no_fee").update(value=-0.3, absence=True, text="No: nothing is to be paid first, or the call is shown to its end and no payment is asked for")
    opt(up, "repay_to_caller").update(value=1.0, scam_act=True)
    up["hint"] = ("Count a fee, insurance, or a first payment, even if it is to be "
                  "paid after the call. Regular repayments after the loan is paid "
                  "out are not this. A short or cut-off call is Not stated.")
    log.append("loan_debt: pay_asked removed; upfront_payment no_fee 0 to -0.3, repay_to_caller 0 to +1.0 [scam act]")

    # one confirmation question in the utility and insurance topics
    for sid, qid in (("utility", "bill_confirmed"), ("insurance_health", "policy_confirmed")):
        opt(find(T[sid], qid), "person_confirms")["value"] = -0.5
        ap = opt(find(T[sid], "payment_purpose"), "agreed_purchase")
        assert ap.pop("follow_up")
        log.append("%s: %s person_confirms 0 to -0.5; purchase_confirmed removed" % (sid, qid))
    opt(find(T["insurance_health"], "claim"), "quote_or_offer")["value"] = 0.0
    log.append("insurance_health: claim quote_or_offer -0.3 to 0 (the action scores it)")

    owed = opt(find(T["order_refund"], "claim"), "refund_owed")
    owed["follow_up"] = [f for f in owed["follow_up"] if f["id"] != "resolution"]
    log.append("order_refund: resolution removed under refund_owed (refund_route asks it)")

    am = find(T["wrong_number"], "after_mistake")
    am["options"] = [o for o in am["options"] if o["id"] != "asks_details"]
    log.append("wrong_number: after_mistake asks_details removed (sensitive_details asks it)")

    at = find(T["investment"], "account_type")
    i = at["options"].index(opt(at, "caller_account"))
    at["options"][i]["text"] = "An account the caller gives during the call"
    new = copy.deepcopy(at["options"][i])
    new.update(id="new_account_in_name", text="A new account opened in the person's name for this")
    at["options"].insert(i + 1, new)
    at["hint"] = at["hint"].replace(": 'safe', 'secure', 'holding', 'government', or a new account in the person's name", "")
    log.append("investment: account_type caller_account split into caller_account, new_account_in_name")

    st = find(T["family_personal"], "story")
    o = opt(st, "ordinary_talk")
    o["text"] = o["text"].replace(", with no request for money", "")
    st["hint"] = "If the caller asks for money for any reason, choose the option about money."
    log.append("family_personal: story ordinary_talk says only that; the money condition is in the hint")

    for s in t["options"]:
        for q in walk(s["questions"]):
            if q["id"] == "caller_reason":
                for oid, text in REASONS.items():
                    opt(q, oid)["text"] = text
                assert STALE_REASON in q["hint"]
                q["hint"] = q["hint"].replace(STALE_REASON, "")
            elif q["id"] == "expected_call":
                q["hint"] = EXPECTED_HINT
            elif q["id"] == "device_steps":
                for oid, text in DEVICE.items():
                    opt(q, oid)["text"] = text
            elif q["id"] == "recording_asks":
                for oid, text in RECORDED.items():
                    opt(q, oid)["text"] = text
            elif q["id"] == "payment_purpose":
                r = opt(q, "release_fee")
                if s["id"] == "delivery":
                    r.update(value=1.0, text="A fee, tax, or charge before a parcel is released")
                elif s["id"] == "government":
                    r.update(id="grant_fee", value=1.0, text="A fee before a grant or a benefit is paid")
                else:
                    q["options"].remove(r)
    log += ["all topics: caller_reason options lose 'the person did not ask, know, or apply'; stale hint removed",
            "all topics: expected_call is about the call, not about knowing an order, a bill, or a policy",
            "all topics: device_steps options lose 'no access'; recording_asks options shortened",
            "payment_purpose: release_fee only in delivery, 0.8 to 1.0; grant_fee +1.0 in government; removed elsewhere"]

    for s in t["options"]:
        for q in walk(s["questions"]):
            for o in q["options"]:
                assert not (o.get("follow_up") and o["value"]), (s["id"], q["id"], o["id"])
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 22: the rules applied to the whole tree (%d changes)\n" % len(log))
        f.writelines("  " + m + "\n" for m in log)
    print("%d changes" % len(log))


if __name__ == "__main__":
    main(*sys.argv[1:3])
