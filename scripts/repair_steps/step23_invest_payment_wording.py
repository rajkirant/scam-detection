"""Step 23: the investment payment question asks what the caller wants.

"Is the person asked to send money?" was answered No when the caller said "you
can make an initial deposit" (A77, B384). The ids and values do not change.

    python scripts/repair_steps/step23_invest_payment_wording.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

PROMPT = "Does the caller want the person to put money in?"
HINT = ("A first deposit counts, even if the caller says \"you can\" or it is "
        "for later. A short or cut-off call is Not stated.")
NO = "No: the call is shown to its end, and the caller wants no money put in"


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    inv = next(s for s in t["options"] if s["id"] == "investment")
    q = next(q for q in inv["questions"] if q["id"] == "invest_payment")
    assert q["prompt"] == "Is the person asked to send money?"
    q["prompt"], q["hint"] = PROMPT, HINT
    next(o for o in q["options"] if o["id"] == "no")["text"] = NO
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 23: investment invest_payment asks '%s'\n" % PROMPT)


if __name__ == "__main__":
    main(*sys.argv[1:3])
