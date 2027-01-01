"""Step 19: full card details to cancel a charge is a scam act.

A company that cancels its own charge does not need the full card number and
security code read out. The value (+1.0) does not change; the mark makes the
scam act rule cancel every minus in the call.

    python scripts/repair_steps/step19_cancel_charge_scam_act.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    n = 0

    def walk(q):
        nonlocal n
        for o in q["options"]:
            if (q["id"], o["id"]) == ("card_purpose", "to_stop_charge"):
                assert o["value"] == 1.0 and not o.get("scam_act")
                o["scam_act"] = True
                n += 1
            for f in o.get("follow_up") or []:
                walk(f)
    for s in t["options"]:
        for q in s["questions"]:
            walk(q)
    assert n
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 19: card details to cancel a charge is a scam act (%d topics)\n"
                "  scam_act: card_purpose=to_stop_charge\n" % n)
    print("%d topics" % n)


if __name__ == "__main__":
    main(*sys.argv[1:3])
