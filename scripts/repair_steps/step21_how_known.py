"""Step 21: ask how the person knows who is calling.

"Is it clear who is calling?" gave -0.3 when the person "clearly recognises
the caller". A greeting by the name just given looks the same in a scam call
and in an honest one. The question now asks how the person knows: by the name
alone is worth 0, and only something the person asked about, that the caller
could answer, lowers the score.

    python scripts/repair_steps/step21_how_known.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    s = next(x for x in t["options"] if x["id"] == "family_personal")
    q = next(q for q in s["questions"] if q["id"] == "identity_check")
    assert any(o["id"] == "known_voice" for o in q["options"])
    q["prompt"] = "How does the person know who is calling?"
    q["hint"] = ("The person greeting the caller by the name the caller has just "
                 "given is the name-only option, however warm the greeting. "
                 "Choose the only-the-two-of-them option only when the person "
                 "asks about it and the caller gives the answer; something the "
                 "caller brings up is not that.")
    keep = [o for o in q["options"] if o["id"] not in ("known_voice", "not_mentioned")]
    nm = next(o for o in q["options"] if o["id"] == "not_mentioned")
    q["options"] = [
        {"id": "name_only", "value": 0.0, "text": "Only by the name the caller gave"},
        {"id": "shared_knowledge", "value": -0.5,
         "text": "By something only the two of them would know, which the person "
                 "asked about and the caller answered"}] + keep + [nm]
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 21: how the person knows who is calling (3 changes)\n"
                "  family_personal: identity_check asks how the person knows the caller\n"
                "  identity_check: known_voice -0.3 removed\n"
                "  identity_check: name_only 0 and shared_knowledge -0.5 added\n")
    print("3 changes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
