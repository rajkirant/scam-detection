"""Step 16: an answer that opens a follow-up is worth 0.

Its value moves into the answers of the follow-up, so each path through the
tree has its value in one place. New value = old answer + old follow-up
answer, kept between -1 and 1. "Not stated" stays 0, so each follow-up that
carries a moved value gets a "the caller gives no reason" answer with it.

Paying to receive a prize is the scam act itself, however it is paid, so
prize_fee "yes" keeps its value and loses its payment_channel follow-up.

    python scripts/repair_steps/step16_door_scores_zero.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

DOORS = {("sensitive_details", "full_id_number"),
         ("sensitive_details", "full_card_or_bank"),
         ("remote_access", "remote_control")}


def questions(qs):
    for q in qs:
        yield q
        for o in q["options"]:
            yield from questions(o.get("follow_up") or [])


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    log = []
    for s in t["options"]:
        for q in list(questions(s["questions"])):
            for o in q["options"]:
                if (q["id"], o["id"]) in DOORS and o["value"]:
                    f, = o["follow_up"]
                    door, moved = o["value"], []
                    for x in f["options"]:
                        if x["id"] == "not_mentioned":
                            continue
                        old = x["value"]
                        x["value"] = max(-1.0, min(1.0, round(old + door, 2)))
                        moved.append("%s %+.1f to %+.1f" % (x["id"], old, x["value"]))
                    i = next(i for i, x in enumerate(f["options"]) if x["id"] == "not_mentioned")
                    f["options"].insert(i, {"id": "no_reason", "value": door,
                                            "text": "The caller asks for it but gives no reason"})
                    o["value"] = 0.0
                    log.append("%s: %s=%s %+.1f to 0; %s: %s, no_reason %+.1f (new)" % (
                        s["id"], q["id"], o["id"], door, f["id"], ", ".join(moved), door))
                elif (q["id"], o["id"]) == ("prize_fee", "yes") and o.get("follow_up"):
                    del o["follow_up"]
                    log.append("%s: prize_fee=yes keeps %+.1f, payment_channel removed"
                               % (s["id"], o["value"]))
        for q in questions(s["questions"]):
            for o in q["options"]:
                assert not (o.get("follow_up") and o["value"]), (s["id"], q["id"], o["id"])
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 16: an answer that opens a follow-up is worth 0 (%d changes)\n" % len(log))
        f.writelines("  " + m + "\n" for m in log)
    print("%d changes" % len(log))


if __name__ == "__main__":
    main(*sys.argv[1:3])
