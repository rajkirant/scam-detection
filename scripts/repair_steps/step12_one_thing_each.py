"""Step 12: one thing per question and per option.

Questions that asked two things are split:
  pressure        -> time_pressure ("Is the person pressed to act now?")
                     and secrecy ("Does the caller ask the person to keep the
                     call secret?")
  payment_asked   -> pay_asked (pay money) and move_asked (move the person's
                     own money to another account); the same split for the
                     "pay or move" answer of requested_action
  remote_access   -> remote_access (the caller connects to, sees, or controls
                     the device) and device_steps (the person is told to do
                     something on the device themselves)
  verification    -> one question whose answers say how checking is handled;
                     the old "Yes" answer held three things and only opened
                     a follow-up that told them apart

Options that gave two kinds of thing are split into one option per kind,
each keeping the old value, flags, and follow-ups. An option may still list
examples of one kind, such as gift cards, prepaid cards, or vouchers.

    python scripts/repair_steps/step12_one_thing_each.py \
        knowledge/mcq_ontology_contextual.json knowledge/mcq_ontology_contextual.json
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mcq_ontology as M  # noqa: E402

NM = {"id": "not_mentioned", "text": "Not stated", "value": 0.0}

# (question id, option id) -> [(new id, text)], each half keeps the old value
SPLITS = {
    ("card_purpose", "to_fix_or_unblock"): [
        ("to_fix_account", "To fix, unblock, or protect an account"),
        ("to_stop_charge", "To cancel or stop a charge or a subscription")],
    ("id_purpose", "to_check_or_update_records"): [
        ("to_check_identity", "To check who the person is, in a call the person did not ask for"),
        ("to_update_records", "To check, confirm, or update records, cover, or benefits, in a call the person did not ask for")],
    ("caller_reason", "unexpected_windfall"): [
        ("windfall", "To say the person has won, been selected, or is owed money, for something the person did not enter or apply for"),
        ("paid_work", "To offer paid work or a paid task the person did not apply for")],
    ("payment_channel", "existing_method"): [
        ("method_on_file", "A card or an account already on file"),
        ("invoice_later", "An ordinary invoice to pay later")],
    ("payment_channel", "crypto_or_gold"): [
        ("crypto", "Cryptocurrency or a crypto ATM"),
        ("gold", "Gold or other precious metals")],
    ("after_unexpected", "still_wants"): [
        ("wants_fee", "A fee before it is released or delivered"),
        ("wants_details", "Card, bank, or personal details"),
        ("wants_key_press", "A key press")],
    ("refund_route", "needs_details_or_access"): [
        ("needs_details", "Only after the person gives card or bank details"),
        ("needs_access", "Only after the person lets the caller connect to the computer")],
    ("resolution", "through_caller"): [
        ("via_caller_details", "Only by giving details to the caller"),
        ("via_caller_key", "Only by pressing a key"),
        ("via_caller_access", "Only by letting the caller connect to the computer")],
    ("resolution", "through_own_account"): [
        ("own_account", "By the person in their own account or app"),
        ("say_if_ordered", "Just by saying whether they placed the order")],
    ("cancel_route", "via_caller_only"): [
        ("via_caller_access", "Only by letting the caller connect to the device"),
        ("via_caller_details", "Only by giving card or bank details to the caller"),
        ("via_caller_number", "Only by calling a number the caller gives")],
    ("cancel_route", "via_own_account"): [
        ("own_account", "In the person's own account"),
        ("no_details_needed", "The caller cancels it with no details or access needed")],
    ("identity_check", "unclear_identity"): [
        ("hides_name", "The caller avoids giving their name"),
        ("explains_voice", "The caller explains why their voice sounds different")],
    ("after_mistake", "turns_to_offer"): [
        ("turns_to_offer", "The caller turns to an offer or an investment"),
        ("asks_details", "The caller asks for the person's details")],
    ("recording_asks", "recording_press_key"): [
        ("press_key", "A recorded message that asks the person to press a key to speak to someone"),
        ("call_number", "A recorded message that asks the person to call a number")],
    ("requested_action", "quote_or_agent"): [
        ("written_quote", "Receive a written quote"),
        ("book_agent", "Book a time with an agent")],
}

log = []


def opt(q, oid):
    return next(o for o in q["options"] if o["id"] == oid)


def all_questions(qs):
    for q in qs:
        yield q
        for o in q["options"]:
            yield from all_questions(o.get("follow_up") or [])


def split_options(q, where):
    out = []
    for o in q["options"]:
        halves = SPLITS.get((q["id"], o["id"]))
        if not halves:
            out.append(o)
            continue
        for nid, text in halves:
            n = copy.deepcopy(o)
            n["id"], n["text"] = nid, text
            out.append(n)
        log.append("%s: %s=%s split into %s" % (where, q["id"], o["id"],
                                                ", ".join(h[0] for h in halves)))
    q["options"] = out


# ---- the payment split
def pay_channel(ch):
    """A payment channel question that is about paying only."""
    ch = copy.deepcopy(ch)
    if ch["prompt"] == "How would the money be paid or moved?":
        ch["prompt"] = "How would the money be paid?"
    for o in ch["options"]:
        for f in o.get("follow_up") or []:
            if f["id"] == "account_type":
                f["options"] = [x for x in f["options"] if x["id"] != "own_accounts"]
                ca = opt(f, "caller_account")
                ca["text"] = ("An account the caller gives during the call, such as "
                              "a 'secure', holding, or government account")
                f["hint"] = ("An account the caller reads out, texts, or sends during "
                             "the call counts as the caller's account, whatever they "
                             "call it. The organisation's own account means one "
                             "printed on a bill or a letter, or shown in its website "
                             "or app.")
    return ch


def pay_purpose(pp):
    pp = copy.deepcopy(pp)
    pp["options"] = [o for o in pp["options"] if o["id"] != "keep_safe"]
    return pp


MOVE_TO = {"id": "move_to", "prompt": "Which account would the money go into?",
           "hint": "An account the caller reads out, texts, or sends during the "
                   "call counts as the caller's account, whatever they call it: "
                   "'safe', 'secure', or 'holding'.",
           "options": [
               {"id": "caller_account", "value": 1.0, "scam_act": True,
                "text": "An account the caller gives during the call, such as a 'safe' or 'secure' account"},
               {"id": "new_account_in_name", "value": 1.0, "scam_act": True,
                "text": "A new account opened in the person's name for this"},
               {"id": "own_accounts", "value": -0.8,
                "text": "Only between the person's own existing accounts"},
               NM]}
MOVE_PURPOSE = {"id": "move_purpose", "prompt": "What does the caller say the move is for?",
                "options": [
                    {"id": "keep_safe", "value": 1.0, "scam_act": True,
                     "text": "To keep the money safe from fraud, hackers, or a criminal investigation"},
                    {"id": "other_reason", "value": 0.0, "text": "Another reason"},
                    NM]}


def payment_pair(pa):
    yes = opt(pa, "yes")
    ch, pp = yes["follow_up"]
    assert (ch["id"], pp["id"]) == ("payment_channel", "payment_purpose")
    pay = {"id": "pay_asked", "prompt": "Is the person asked to pay money?",
           "hint": "Choose \"No payment\" only when the call goes on long enough "
                   "that a payment would have come up, such as a call that ends "
                   "with the matter settled; a short or cut-off call is Not "
                   "stated. An offer of free help is not a payment. Sending money "
                   "back, such as returning a refund paid in error, counts as Yes, "
                   "and so does a fee to enrol or to start a service. Moving the "
                   "person's own money to another account is the next question.",
           "options": [
               {"id": "yes", "value": 0.0, "text": "Yes: to pay or send money",
                "follow_up": [pay_channel(ch), pay_purpose(pp)]},
               NM,
               {"id": "no_payment", "value": -0.3, "absence": True,
                "text": "The call is shown to its end, and no payment is asked for"}]}
    move = {"id": "move_asked",
            "prompt": "Is the person asked to move their own money to another account?",
            "hint": "Moving savings or a balance into another account, or into a "
                    "new account, counts. Paying a bill, a fee, or a person is the "
                    "payment question, not this one.",
            "options": [
                {"id": "yes", "value": 0.0, "text": "Yes",
                 "follow_up": [copy.deepcopy(MOVE_TO), copy.deepcopy(MOVE_PURPOSE)]},
                {"id": "no", "value": 0.0, "absence": True, "text": "No"},
                NM]}
    return pay, move


def split_requested_action(ra, where):
    out = []
    for o in ra["options"]:
        if o["id"] != "pay_or_move":
            out.append(o)
            continue
        ch, pp = o["follow_up"]
        out.append({"id": "pay_money", "value": 0.0,
                    "text": "Pay money, such as to settle a fine or a fee",
                    "follow_up": [pay_channel(ch), pay_purpose(pp)]})
        out.append({"id": "move_money", "value": 0.0,
                    "text": "Move their own money to another account, such as a 'secure' account",
                    "follow_up": [copy.deepcopy(MOVE_TO), copy.deepcopy(MOVE_PURPOSE)]})
        log.append("%s: requested_action=pay_or_move split into pay_money, move_money" % where)
    ra["options"] = out
    ra["hint"] = ("If the caller asks for money in any way, choose the pay money "
                  "or the move money option, even when they also ask for "
                  "something else.")


# ---- the other question splits
def pressure_pair(p):
    keep = [o for o in p["options"] if o["id"] != "secrecy"]
    sec = opt(p, "secrecy")
    time_q = {"id": "time_pressure", "prompt": "Is the person pressed to act now?",
              "options": copy.deepcopy(keep)}
    secret_q = {"id": "secrecy", "prompt": "Does the caller ask the person to keep the call secret?",
                "options": [
                    {"id": "secret_asked", "value": sec["value"],
                     "text": "Yes: the caller asks the person to hide the call from family, bank staff, or anyone else"},
                    {"id": "no_secret", "value": 0.0, "absence": True, "text": "No"},
                    NM]}
    return time_q, secret_q


def remote_pair(r):
    rc = copy.deepcopy(opt(r, "remote_control"))
    remote = {"id": "remote_access",
              "prompt": "Does the caller ask to connect to, see, or control the device?",
              "hint": "Software that the caller asks the person to install so that "
                      "the caller can connect, assist remotely, or run a scan counts, "
                      "whatever it is called.",
              "options": [rc,
                          {"id": "no_remote", "value": 0.0, "absence": True,
                           "text": "No: the caller does not connect to the device"},
                          NM]}
    rc["text"] = ("Yes: through remote-control software, such as AnyDesk or "
                  "TeamViewer, or any program, update, patch, or 'session' that "
                  "lets the caller connect")
    steps = {"id": "device_steps",
             "prompt": "Is the person told to do something on the device themselves?",
             "hint": "The first option is the trick of showing ordinary system "
                     "screens or command output as 'proof' of a problem. Helping "
                     "someone restart, reset, or change a setting is not that trick.",
             "options": [copy.deepcopy(opt(r, i)) for i in
                         ("guided_check_for_proof", "offer_restart_reset", "guided_self_fix")]
             + [{"id": "no_steps", "value": 0.0, "absence": True,
                 "text": "No: nothing is to be done on the device"}, NM]}
    return remote, steps


def verification_one(v):
    how = opt(v, "yes")["follow_up"][0]
    assert how["id"] == "verification_how"
    opts = [copy.deepcopy(o) for o in how["options"] if o["id"] != "not_mentioned"]
    no = copy.deepcopy(opt(v, "no"))
    return {"id": "verification",
            "prompt": "What does the call say about checking that the caller is genuine?",
            "hint": "A caller saying their own name, company, or department is not "
                    "a way to check them. " + how["hint"],
            "options": opts + [no, NM]}


def main(src, dst):
    t = json.loads(Path(src).read_text(encoding="utf-8"))
    for s in t["options"]:
        new = []
        for q in s["questions"]:
            if q["id"] == "pressure":
                new += pressure_pair(q)
                log.append("%s: pressure split into time_pressure, secrecy" % s["id"])
            elif q["id"] == "payment_asked":
                new += payment_pair(q)
                log.append("%s: payment_asked split into pay_asked, move_asked" % s["id"])
            elif q["id"] == "remote_access":
                new += remote_pair(q)
                log.append("%s: remote_access split into remote_access, device_steps" % s["id"])
            elif q["id"] == "verification":
                new.append(verification_one(q))
                log.append("%s: verification asks one thing, its Yes answer removed" % s["id"])
            else:
                new.append(q)
        s["questions"] = new
        for q in list(all_questions(s["questions"])):
            if q["id"] == "requested_action":
                split_requested_action(q, s["id"])
            if q["id"] == "payment_channel" and q["prompt"] == "How would the money be paid or moved?":
                fixed = pay_channel(q)
                q.clear()
                q.update(fixed)
        for q in list(all_questions(s["questions"])):
            split_options(q, s["id"])
        if s.get("ask") is not None or s["questions"]:
            s["ask"] = [q["id"] for q in s["questions"]]
    probs = M.check_ontology(t)
    assert not probs, probs
    json.dump(t, open(dst, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    with Path(dst).with_name(Path(dst).stem + "_changes.txt").open("a", encoding="utf-8") as f:
        f.write("\nstep 12: one thing per question and per option (%d changes)\n" % len(log))
        for m in log:
            f.write("  " + m + "\n")
    print("%d changes" % len(log))


if __name__ == "__main__":
    main(*sys.argv[1:3])
