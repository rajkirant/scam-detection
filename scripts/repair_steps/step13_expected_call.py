"""Step 13: ask whether the person expected the call.

When the caller rang, the first follow-up is now "Was the person expecting
this call?". It replaces two answers that held the same fact (rule 3):
  - caller_reason "To follow up something the person confirms they did or
    arranged themselves", and
  - person_knew, the follow-up asking whether the person already knew about
    the problem, which is removed.
The new "expected" answer is words anyone can say, so a scam act cancels it.

    python scripts/repair_steps/step13_expected_call.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

EXPECTED = {
    "id": "expected_call", "prompt": "Was the person expecting this call?",
    "hint": "Choose Yes only when the person says, in their own words, that "
            "they arranged the call, asked to be called back, or started what "
            "it is about, such as an order, a form, an appointment, or a "
            "complaint. The caller saying so is not enough.",
    "options": [
        {"id": "expected", "value": -0.5, "cancelled_by_scam_act": True,
         "text": "Yes: the person says they arranged it or were waiting for it"},
        {"id": "not_expected", "value": 0.0,
         "text": "No: the call is unexpected, or the person only agrees with the caller"},
        {"id": "not_mentioned", "value": 0.0, "text": "Not stated"}]}


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    log = []
    for s in t["options"]:
        for q in s["questions"]:
            if q["id"] != "contact_origin":
                continue
            rang = next(o for o in q["options"] if o["id"] == "caller_rang")
            fu = rang.setdefault("follow_up", [])
            assert not any(f["id"] == "expected_call" for f in fu)
            for f in fu:
                if f["id"] != "caller_reason":
                    continue
                f["options"] = [o for o in f["options"] if o["id"] != "known_earlier_contact"]
                for o in f["options"]:
                    if o.get("follow_up"):
                        o["follow_up"] = [x for x in o["follow_up"] if x["id"] != "person_knew"]
                        if not o["follow_up"]:
                            del o["follow_up"]
            fu.insert(0, copy.deepcopy(EXPECTED))
            log.append("%s: caller_rang asks expected_call first; caller_reason loses "
                       "known_earlier_contact and person_knew" % s["id"])
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 13: was the person expecting the call (%d changes)\n" % len(log))
        for m in log:
            f.write("  " + m + "\n")
    print("%d changes" % len(log))


if __name__ == "__main__":
    main(*sys.argv[1:3])
