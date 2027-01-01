"""Step 14: the ID purpose says only the purpose.

"In a call the person did not ask for" was written into two purposes, and
"for an application the person started" repeated it the other way round.
Whether the person arranged the call is now asked once, by expected_call
(step 13), so the purposes lose it (rule: a condition shared by the
options goes in its own question). The application purpose scores 0.

Also removes a stale sentence from the details hint: it sent one-time codes
to "the first option", which is now the ID number; codes have their own
question, code_asked.

    python scripts/repair_steps/step14_id_purpose.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

TAIL = ", in a call the person did not ask for"
STALE = (" A one-time or verification code sent to a phone or an email is the "
         "first option; the three digits on the back of a card belong with the "
         "card number.")
FIXED = (" The three digits on the back of a card belong with the card number. "
         "A one-time or verification code is not a detail here: it has its own "
         "question.")


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    n = 0
    for s in t["options"]:
        for q in s["questions"]:
            if q["id"] != "sensitive_details":
                continue
            assert STALE in q["hint"], s["id"]
            q["hint"] = q["hint"].replace(STALE, FIXED)
            idq = next(o for o in q["options"] if o["id"] == "full_id_number")["follow_up"][0]
            assert idq["id"] == "id_purpose"
            for o in idq["options"]:
                if o["text"].endswith(TAIL):
                    o["text"] = o["text"][:-len(TAIL)]
                if o["id"] == "application_by_person":
                    o["id"], o["value"] = "process_application", 0.0
                    o["text"] = "To process an application or a service"
            idq.pop("hint", None)
            n += 1
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 14: the ID purpose says only the purpose (%d topics)\n"
                "  id_purpose: 'in a call the person did not ask for' removed from two options\n"
                "  id_purpose: application_by_person (-0.5) becomes process_application (0)\n"
                "  sensitive_details: stale hint about codes being the first option fixed\n" % n)
    print("%d topics" % n)


if __name__ == "__main__":
    main(*sys.argv[1:3])
