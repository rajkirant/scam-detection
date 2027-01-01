"""Step 26: correct the hints that earlier steps left out of date.

Every hint was read against its question and answers. Some told the model to
avoid an answer that has had its own follow-up since steps 12 to 22 (who
confirms the bill, who named the website), or named an answer or a question
that is not there any more. Only hints change.

    python scripts/repair_steps/step26_stale_hints.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

# (question id, old words, new words)
EDITS = [
    # purchase_confirmed and bill_confirmed ask who confirms it
    ("payment_purpose",
     "The ordered-or-owed option needs the person to say they ordered it or "
     "know the bill. A bill or a debt that only the caller says is unpaid is "
     "not that: if it must be paid on this call to keep a service on, choose "
     "the keep-a-service option.",
     "A bill or a tax the caller says is owed is the ordered-or-owed option, "
     "even when only the caller says so. If it must be paid on this call to "
     "keep a service on, choose the keep-a-service option."),
    # policy_confirmed asks it
    ("claim",
     " The existing policy option needs the person to say they have this "
     "policy, or to have raised the claim or the change themselves. A caller "
     "who only says the call is about the person's cover, an update, or a "
     "renewal has not shown that.",
     " An update or a renewal of the person's cover is the existing policy "
     "option, even when only the caller says so."),
    # payment_channel and bill_confirmed ask it
    ("claim",
     "The overdue bill option needs the normal ways to pay: the person's "
     "online account, the details printed on the bill, or the company's "
     "office. A caller who reads out a bank account for the payment, or wants "
     "it paid on this call, is not offering the normal ways to pay: choose "
     "Not stated unless another option fits.",
     "Choose the cut-off option only when the caller says the supply will be "
     "cut off within hours."),
    # channel_source asks who named it
    ("payment_channel",
     " The organisation's own website, app, or office means one the person "
     "already uses or can find themselves. A website, a link, a portal, or a "
     "payment page named by a caller who rang the person is not that: choose "
     "by how the money is paid there, or Not stated.",
     " A website, a portal, or an app the caller says is the organisation's "
     "own is the organisation's-own option, even when only the caller says "
     "so."),
    ("payment_channel", "; the next question asks what kind of account it is.",
     "."),
    ("pay_asked", " Moving the person's own money to another account is the "
     "next question.",
     " Moving the person's own money to another account is not a payment."),
    ("move_asked", "Paying a bill, a fee, or a person is the payment "
     "question, not this one.", "Paying a bill, a fee, or a person does not."),
    # there is no such answer any more
    ("resolution", "Sending money back to the caller is sorting it out "
     "through the caller, whatever way of paying is named.", ""),
    ("story", "If the caller asks for money for any reason, choose the option "
     "about money.", "If the caller asks for money for any reason, choose the "
     "emergency or the travel option."),
    ("device_steps", "The first option is the trick", "The 'proof' option is "
     "the trick"),
    # said twice
    ("verification", " The caller's own name, company, or department is not "
     "proof.", ""),
]


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    used = [0] * len(EDITS)

    def walk(q):
        for i, (qid, old, new) in enumerate(EDITS):
            if q["id"] == qid and old in (q.get("hint") or ""):
                q["hint"] = q["hint"].replace(old, new).strip()
                used[i] += 1
        if q.get("hint") == "":
            del q["hint"]
        for o in q["options"]:
            for f in o.get("follow_up") or []:
                walk(f)
    for s in t["options"]:
        for q in s.get("questions") or []:
            walk(q)
    assert all(used), used
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 26: stale hints corrected\n" + "".join(
            "  %s (%d places)\n" % (q, n) for (q, _, _), n in zip(EDITS, used)))
    print(used)


if __name__ == "__main__":
    main(*sys.argv[1:3])
