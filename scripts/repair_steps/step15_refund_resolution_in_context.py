"""Step 15: ask how the order is sorted out only where it applies.

"How is the order or charge to be sorted out?" was asked of every order or
refund call. For a refund paid in error, the payment question already says
how the money goes back, and it also asks who named the website; the
resolution question scored "own account" -1.0 without asking that, so the
two overlapped. The resolution question is now a follow-up of the claims it
fits (an unknown order, a refund owed, an order update), not of
"a refund was paid in error".

    python scripts/repair_steps/step15_refund_resolution_in_context.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

UNDER = ("unrecognised_order", "refund_owed", "order_update")


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    s = next(x for x in t["options"] if x["id"] == "order_refund")
    res = next(q for q in s["questions"] if q["id"] == "resolution")
    claim = next(q for q in s["questions"] if q["id"] == "claim")
    s["questions"] = [q for q in s["questions"] if q["id"] != "resolution"]
    s["ask"] = [i for i in s["ask"] if i != "resolution"]
    for o in claim["options"]:
        if o["id"] in UNDER:
            o.setdefault("follow_up", []).append(copy.deepcopy(res))
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 15: order resolution asked in context (1 change)\n"
                "  order_refund: resolution becomes a follow-up of claim=%s, "
                "not of overpaid_refund\n" % ", ".join(UNDER))
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:3])
