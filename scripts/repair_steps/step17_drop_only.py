"""Step 17: the details options say only what detail was asked.

"Only a reference number" also said that nothing else risky was asked, which
the payment, code, and remote access questions decide (rule 4, no
overlapping questions). "Only" is dropped from the details options, and the
reference number goes from -0.8 to -0.3, the same as no details asked.

    python scripts/repair_steps/step17_drop_only.py \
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
    for s in t["options"]:
        for q in s["questions"]:
            if q["id"] != "sensitive_details":
                continue
            for o in q["options"]:
                if o["text"].startswith("Only "):
                    rest = o["text"][5:]
                    o["text"] = rest[0].upper() + rest[1:]
                if o["id"] == "reference_only":
                    assert o["value"] == -0.8
                    o["id"], o["value"] = "reference_number", -0.3
            n += 1
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 17: 'only' dropped from the details options (%d topics)\n"
                "  sensitive_details: reference_only -0.8 becomes reference_number -0.3\n" % n)
    print("%d topics" % n)


if __name__ == "__main__":
    main(*sys.argv[1:3])
