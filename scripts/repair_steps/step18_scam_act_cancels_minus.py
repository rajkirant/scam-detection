"""Step 18: a scam act cancels every minus.

Step 9 let a scam act cancel only the minus answers marked by hand as free
words (cancelled_by_scam_act). A scam act now cancels every minus answer in
the call (mcq_ontology.apply_scam_act_rule), so the marks have no use and
are removed. The scam_act marks and all values stay. A call without a scam
act is scored as before.

    python scripts/repair_steps/step18_scam_act_cancels_minus.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    removed = []

    def walk(q):
        for o in q["options"]:
            if o.pop("cancelled_by_scam_act", None):
                removed.append("%s=%s" % (q["id"], o["id"]))
            for f in o.get("follow_up") or []:
                walk(f)
    for s in t["options"]:
        for q in s["questions"]:
            walk(q)
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 18: a scam act cancels every minus (%d marks removed)\n"
                "  cancelled_by_scam_act removed from: %s\n"
                % (len(removed), ", ".join(sorted(set(removed)))))
    print("%d marks removed" % len(removed))


if __name__ == "__main__":
    main(*sys.argv[1:3])
