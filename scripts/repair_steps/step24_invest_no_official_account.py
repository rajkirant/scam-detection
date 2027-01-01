"""Step 24: no "organisation's own account" answer in the investment topic.

The caller offers the investment and names the website, so an account shown
there proves nothing. The answer (-1.0) was chosen for A77, where the caller
never says which account the money goes to. Other topics keep it: there a bill
or a letter the person already holds can show the account.

    python scripts/repair_steps/step24_invest_no_official_account.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

HINT = ("An account the caller reads out, texts, or sends during the call "
        "counts as the caller's account, whatever they call it.")


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    inv = next(s for s in t["options"] if s["id"] == "investment")
    n = 0

    def walk(q):
        nonlocal n
        if q["id"] == "account_type":
            keep = [o for o in q["options"] if o["id"] != "official_account"]
            assert len(keep) == len(q["options"]) - 1
            q["options"], q["hint"] = keep, HINT
            n += 1
        for o in q["options"]:
            for f in o.get("follow_up") or []:
                walk(f)
    for q in inv["questions"]:
        walk(q)
    assert n == 1, n
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 24: investment account_type loses official_account\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
