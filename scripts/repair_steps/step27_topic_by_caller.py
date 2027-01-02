"""Step 27: the topic question says to choose by who is calling.

Three family calls that ask for money went to the loan or the bank topic
(A84, B298, B436), and a power company's bill to the billing topic (B482).

    python scripts/repair_steps/step27_topic_by_caller.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

LINE = ("Choose by who is calling: a friend or a relative asking for money is "
        "the family topic, and a power company is the electricity topic. ")


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    assert "who is calling" not in t["hint"]
    t["hint"] = LINE + t["hint"]
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 27: topic hint: choose by who is calling\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
