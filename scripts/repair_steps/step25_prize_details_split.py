"""Step 25: the prize topic asks about each kind of detail on its own.

"Which details does the caller ask for?" took one answer, so a name or an
address could hide a request for bank details (B299, B312, B392, B469). It
becomes three questions: card or bank details, an ID number, other details.
The -0.3 for "no details asked" is shared, -0.1 each.

    python scripts/repair_steps/step25_prize_details_split.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

END = "No: the call is shown to its end, and no "
STATE = {"id": "not_mentioned", "text": "Not stated", "value": 0.0}


def no(oid, what):
    return {"id": oid, "text": END + what + " asked for", "value": -0.1,
            "absence": True}


def split(q):
    o = {x["id"]: x for x in q["options"]}
    return [
        {"id": "card_or_bank_asked",
         "prompt": "Does the caller ask for card or bank account details?",
         "hint": "Bank account information or a bank account number counts. "
                 "Only the last digits does not count.",
         "options": [{"id": "yes", "text": "Yes", "value": 0.0,
                      "follow_up": o["full_card_or_bank"]["follow_up"]},
                     no("no", "card or bank details are"), dict(STATE)]},
        {"id": "id_number_asked",
         "prompt": "Does the caller ask for an ID number?",
         "hint": "A Social Security, Medicare, tax, or passport number counts. "
                 "Only the last digits does not count.",
         "options": [{"id": "yes", "text": "Yes", "value": 0.0,
                      "follow_up": o["full_id_number"]["follow_up"]},
                     no("no", "ID number is"), dict(STATE)]},
        {"id": "other_details",
         "prompt": "Which other details does the caller ask for?",
         "hint": "A one-time code is not a detail here.",
         "options": [o["basic_identity"],
                     dict(o["last_digits"],
                          text="Only the last few digits of a number"),
                     o["reference_number"],
                     no("none_asked", "other details are"), dict(STATE)]}]


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    s = next(s for s in t["options"] if s["id"] == "prize_reward")
    i = next(i for i, q in enumerate(s["questions"])
             if q["id"] == "sensitive_details")
    new = split(s["questions"][i])
    s["questions"][i:i + 1] = new
    a = s["ask"].index("sensitive_details")
    s["ask"][a:a + 1] = [q["id"] for q in new]
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 25: prize_reward sensitive_details split into %s\n"
                % ", ".join(q["id"] for q in new))


if __name__ == "__main__":
    main(*sys.argv[1:3])
