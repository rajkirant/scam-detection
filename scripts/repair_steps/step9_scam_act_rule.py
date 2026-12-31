"""Step 9: a scam act cancels the free words.

Some minus answers rest only on words anyone can say: "I applied for it",
"yes, I got that letter", "there are some risks". An attacker adds them for
free, and each one cancels a real scam act such as "pay a fee first".

This step marks the scam acts (scam_act) and the free words
(cancelled_by_scam_act). The detector then scores a free-words answer 0
whenever the same call has a scam act (mcq_ontology.apply_scam_act_rule).
Values are not changed.

    python scripts/repair_steps/step9_scam_act_rule.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

# (question id, option id): asking for one of these is the scam itself
SCAM_ACTS = {
    ("payment_channel", "gift_cards"), ("payment_channel", "crypto_or_gold"),
    ("payment_channel", "cash_courier"), ("payment_channel", "caller_platform"),
    ("account_type", "caller_account"),
    ("payment_purpose", "refundable_deposit"), ("payment_purpose", "avoid_trouble"),
    ("payment_purpose", "keep_safe"), ("payment_purpose", "release_fee"),
    ("prize_fee", "yes"), ("upfront_payment", "fee_first"),
    ("refund_route", "fee_first"), ("withdrawal", "fee_to_withdraw"),
    ("claim", "overpaid_refund"), ("claim", "changed_bank_details"),
    ("code_asked", "code_requested"),
    ("remote_access", "guided_check_for_proof"),
    ("remote_purpose", "show_problem"), ("remote_purpose", "refund_or_payment"),
    ("remote_purpose", "online_banking"),
    ("card_purpose", "to_receive_money"), ("card_purpose", "to_verify_identity"),
    ("id_purpose", "id_suspended_or_misused"),
    ("id_purpose", "to_check_or_update_records"),
}
# (question id, option id): minus points from words alone
FREE_WORDS = {
    ("caller_reason", "known_earlier_contact"),
    ("person_knew", "knew"),
    ("purchase_confirmed", "person_confirms"),
    ("promise", "normal_terms"),
    ("returns", "risks_explained"),
}


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    found = {"scam_act": set(), "cancelled_by_scam_act": set()}
    marks = []

    def walk(q, where):
        for o in q["options"]:
            key = (q["id"], o["id"])
            for flag, keys in (("scam_act", SCAM_ACTS),
                               ("cancelled_by_scam_act", FREE_WORDS)):
                if key in keys:
                    o[flag] = True
                    found[flag].add(key)
                    marks.append("%s: %s/%s=%s" % (flag, where, q["id"], o["id"]))
            for f in o.get("follow_up") or []:
                walk(f, "%s/%s=%s" % (where, q["id"], o["id"]))
    for q in t["common_questions"]:
        walk(q, "common")
    for s in t["options"]:
        for q in s.get("questions", []):
            walk(q, s["id"])
    missing = (SCAM_ACTS - found["scam_act"]) | (FREE_WORDS - found["cancelled_by_scam_act"])
    assert not missing, "not in the tree: %s" % sorted(missing)
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    log = Path(dst).with_name(Path(dst).stem + "_changes.txt")
    with log.open("a", encoding="utf-8") as f:
        f.write("\nstep 9: a scam act cancels the free words (%d marks)\n" % len(marks))
        for m in marks:
            f.write("  " + m + "\n")
    print("%d scam-act marks, %d free-words marks" % (
        sum(m.startswith("scam_act") for m in marks),
        sum(m.startswith("cancelled") for m in marks)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
