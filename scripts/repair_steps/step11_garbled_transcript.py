"""Step 11: a garbled transcript is undecided.

The topic question gets one more answer: the transcript is too garbled to
tell what the caller wants. It opens no questions, so the score stays 0 and
the call is labelled undetermined, to be checked, instead of being scored
from guesses. "Other" no longer says "or not clear from the call", which
would overlap the new answer.

    python scripts/repair_steps/step11_garbled_transcript.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

GARBLED = {"id": "garbled",
           "text": "Cannot tell: the transcript is too garbled to follow what "
                   "the caller wants",
           "questions": []}
HINT = ("Choose the garbled answer only when the words are so broken or "
        "mixed up that the caller's request cannot be understood at all. A "
        "transcript with some errors, missing words, or a short gap is still "
        "readable: choose its topic.")


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    other = next(o for o in t["options"] if o["id"] == "other")
    assert other["text"] == "Something else, or not clear from the call", other["text"]
    other["text"] = "Something else that none of these describe"
    assert not any(o["id"] == "garbled" for o in t["options"])
    t["options"].append(GARBLED)
    t["hint"] = HINT
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 11: a garbled transcript is undecided (3 changes)\n"
                "  root: new answer garbled, no questions, so the score stays 0\n"
                "  root: hint on when to choose it\n"
                "  root: other no longer says 'or not clear from the call'\n")
    print("3 changes")


if __name__ == "__main__":
    main(*sys.argv[1:3])
