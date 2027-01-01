"""Step 20: family and friend calls that ask for money.

Two changes, in the family topic only:
  - "How would the money be paid?" gets an answer for payment apps and money
    transfer services (+0.5). Most of these calls use one and no option fitted.
  - A request for money for an emergency, or to travel, is a scam act, so a
    familiar voice or "no rush" no longer hides it. The values do not change.

A real relative can make the same request, so an honest call of this kind is
also labelled a scam. This is accepted: the transcript cannot tell the two
apart, and the label asks the person to check before paying.

    python scripts/repair_steps/step20_family_money.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    s = next(x for x in t["options"] if x["id"] == "family_personal")
    story = next(q for q in s["questions"] if q["id"] == "story")
    for oid in ("emergency_money", "travel_money"):
        o = next(o for o in story["options"] if o["id"] == oid)
        assert o["value"] == 0.8 and not o.get("scam_act")
        o["scam_act"] = True
    pay = next(q for q in s["questions"] if q["id"] == "pay_asked")
    yes = next(o for o in pay["options"] if o["id"] == "yes")
    ch = next(f for f in yes["follow_up"] if f["id"] == "payment_channel")
    i = next(i for i, o in enumerate(ch["options"]) if o["id"] == "bank_transfer")
    ch["options"].insert(i, {
        "id": "payment_app", "value": 0.5,
        "text": "A payment app or a money transfer service, such as PayPal, "
                "Venmo, Zelle, or Western Union"})
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 20: family and friend calls that ask for money (3 changes)\n"
                "  family_personal: scam_act on story=emergency_money, travel_money\n"
                "  family_personal: payment_channel gets payment_app +0.5\n")
    print("3 changes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
