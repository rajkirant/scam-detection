"""Step 10: no common questions.

Every question is now asked as a follow-up of an answer. The common
questions, which were put to every call, become each topic's own copies:
they follow the topic answer, in the same order the call asked them before,
and a topic that skipped a common question simply has no copy of it. A copy
can now be worded or changed for its topic without touching the others.

Also removes one overlap: "security codes" was an option of the details
question and also a question of its own (code_asked). It stays only in
code_asked.

    python scripts/repair_steps/step10_no_common_questions.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402


def drop_option(q, oid):
    n = len(q["options"])
    q["options"] = [o for o in q["options"] if o["id"] != oid]
    return n - len(q["options"])


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    log = []
    for s in t["options"]:
        order = M.question_order(t, s)
        own = []
        for path, q in order:
            q = copy.deepcopy(q)
            if path.startswith("common/"):
                log.append("%s: own copy of common/%s" % (s["id"], q["id"]))
            if q["id"] == "sensitive_details" and drop_option(q, "security_codes"):
                log.append("%s: sensitive_details loses security_codes "
                           "(code_asked covers it)" % s["id"])
            own.append(q)
        s["questions"] = own
        s["ask"] = [q["id"] for q in own]
        s.pop("skip", None)
    t["common_questions"] = []
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 10: no common questions (%d changes)\n" % len(log))
        for m in log:
            f.write("  " + m + "\n")
    print("%d changes" % len(log))


if __name__ == "__main__":
    main(*sys.argv[1:3])
