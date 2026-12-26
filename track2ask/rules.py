"""Deterministic two-field update for a closed English shuttle query.
No corpus reads, fit stage, prompt IDs, version numbers or evidence labels.
Public call update(options, initial, current, message, relative=True).
Route bit 2, date bit 1. The calling script extracts the fixed initial state.
"""

import re
import unicodedata as ud


def norm(x):
    s = ud.normalize("NFKC", x).lower().replace("’", "'")
    s = re.sub(r"\b(?:won't|can't|cannot)\b", "not", s)
    s = s.replace("n't", " not").replace("i'd", "i would")
    s = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def mark(options, text):
    cities = [norm(c) for c in options[0][0][5:].split(" to ")]
    dates = [norm(options[i][1]) for i in (0, 1)]
    assert len(set(cities)) == 2 and len(set(dates)) == 2
    vals = {v: f"city{i}" for i, v in enumerate(cities)}
    s = norm(text)
    s = re.sub(
        r"\b(?:"
        + "|".join(re.escape(c) for c in sorted(cities, key=len, reverse=True))
        + r")\b",
        lambda m: vals[m[0]],
        s,
    )
    for i, d in enumerate(dates):
        month, day = d.split()
        rx = rf"\b(?:{month}\s+0?{int(day)}|0?{int(day)}\s+(?:of\s+)?{month})\b"
        s = re.sub(rx, "date" + str(i), s)
    s = re.sub(r"(?<=\w)[-/–—](?=\w)", " ", s)
    return s


def neg(p):
    return bool(
        re.search(
            r"\b(?:not|except|avoid|instead of|rather than|forget|scratch|ignore|anything but|no longer|cancel|never|wrong|reject|drop)\s+(?:(?:on|use|using|taking|take|choose|to|the|from|going|for|make it)\s+){0,3}$",
            p,
        )
    )


def explicit(s):
    # Latest affirmative date. In a two-date menu, a rejected date entails the other.
    z = {}
    for m in re.finditer(r"\bdate([01])\b", s):
        n = int(m[1])
        z["date"] = (n ^ int(neg(s[: m.start()])), "explicit")
    # Process pairs as single route mentions to avoid reversing both cities twice.
    for m in re.finditer(
        r"\bcity([01])\b(?:\s*(?:(?!\bcity[01]\b|[.!?;]).){0,80}?\bcity([01])\b)?", s
    ):
        p = s[: m.start()]
        n = int(m[1])
        body = m[0].split(" ", 1)[-1]
        if m[2] and m[1] != m[2]:
            # Explicit reverse syntax "to X from Y", "arrive X and depart Y".
            rev = bool(
                re.search(r"\b(?:from|origin|depart(?:ure|ing)?|start(?:ing)?)\b", body)
            )
            rev |= bool(
                re.search(
                    r"\b(?:end|destination|arrive|finish|arrival)\s+(?:(?:at|in|city|is|to)\s+){0,3}$",
                    p,
                )
            )
            negp = bool(
                re.search(
                    r"\b(?:not|except|instead of|rather than|no longer|forget|scratch|cancel|avoid|reject|ignore)\s+(?:(?:the|trip|from|to|take|route|go|going|use|using)\s+){0,3}$",
                    p,
                )
            )
            z["route"] = (n ^ int(rev) ^ int(negp), "explicit")
        else:
            # Single city with an unambiguous role.
            a = bool(
                re.search(
                    r"\b(?:depart(?:ure|ing)?|origin|leave|leaving|start(?:ing)?|board(?:ing)?|from|out of)\s+(?:(?:at|in|to|as|point|out|from|city|is|of|will|be)\s+){0,4}$",
                    p,
                )
            )
            b = bool(
                re.search(
                    r"\b(?:arrival|destination|end(?:ing)?|arriv(?:e|ing)|towards?|bound for|finish|into|to)\s+(?:(?:at|in|to|as|point|city|is|of|will|be)\s+){0,3}$",
                    p,
                )
            )
            if a or b:
                z["route"] = (n ^ int(not a) ^ int(neg(p)), "explicit")
    return z


field = {
    "route": r"directions?|routes?|origins?|destinations?|ends?|starting point|departure(?: city| point)?|arrival(?: city| point)?|cities|city|places?|towns?|locations?|endpoints?|stops?|legs?|order|way|where|journey|itinerar(?:y|ies)|trips?|path",
    "date": r"dates?|days?|when|calendar(?: day)?|timing|times?",
}
switch = r"flip(?:ped|ping)?|revers(?:e|ed|ing|al)|swapp?(?:ed|ing)?|interchang(?:e|ing|ed)|trad(?:e|ed|ing)|exchang(?:e|ed|ing)|switch(?:ed|ing)?|chang(?:e|ed|ing)|mov(?:e|ed|ing)|shift(?:ed|ing)?|alternat(?:e|ive)|other|different|opposite|invert(?:ed)?|wrong|new|another|replace|instead|reschedule|rotate|reorder|mixed up|the other one|update"
hold = r"keep(?:ing)?|confirm(?:ed)?|stick(?:ing)?(?: with)?|hold|leave|retain(?:ed)?|stay(?:s|ing)?|preserve|maintain|unchanged|same|current|latest|as is|as it is|as they are|as before|as agreed|alone|fixed|stands?|still|remains?|that very|recent|this|that|now|do not (?:change|alter|touch|move|switch|swap|reverse)|no (?:more )?changes?(?: to)?"
restore = r"original|originally|initial|initially|first|earlier|previous|prior|at first|go back|back to|restore|return to|reinstate|revert|undo|cancel the change|unwind|before (?:the |my )?(?:last )?(?:change|edit|update|correction)"
flip_route = r"\b(?:reverse|reversal|swap|flip|invert|exchange|interchange|swap back|opposite|round the other way|turn (?:it|that|things|the trip) (?:around|round)|other way|way (?:home|back)|outbound|inbound|return leg|there and back|backwards?)\b"
flip_date = r"\b(?:reschedule|postpone|different day|day after|date instead)\b"
confirm = r"\b(?:yes|okay|ok|fine|right|correct|confirmed?|looks? good|go ahead|book it|do that|that works|stick with|keep|as is|as it is|no (?:more |further )?changes?|nothing else|leave it|all set|unchanged|proceed|go with|keep it|sounds good)\b"


def lexical(s):
    ans = {}
    # Carry one explicit action onto coordinated nouns e.g. 'switch route and date'.
    s = re.sub(
        r"\b(change|switch|swap|reverse|restore|keep|undo|reset)\s+((?:(?:my|the|both|our|that)\s+){0,2}(?:"
        + field["route"]
        + "|"
        + field["date"]
        + r"))\s+and\s+(?=(?:the |my |our )?(?:"
        + field["route"]
        + "|"
        + field["date"]
        + r")\b)",
        r"\1 \2 and \1 ",
        s,
    )
    for clause in re.split(
        r"[.!?;:,]|\b(?:but|and|then|except|whereas|however|although|while)\b", s
    ):
        tok = clause.split()
        if not tok:
            continue
        txt = " ".join(tok)
        fields = [
            (m.start(), m.end(), f)
            for f, pattern in field.items()
            for m in re.finditer(r"\b(?:" + pattern + r")\b", txt)
        ]
        if re.search(r"\b(?:both|everything|all|the two)\b", txt) and not fields:
            fields = [(0, 0, "route"), (0, 0, "date")]
        acts = []
        for op, rx in [("restore", restore), ("hold", hold), ("switch", switch)]:
            for m in re.finditer(r"\b(?:" + rx + r")\b", txt):
                act = op
                if neg(txt[: m.start()]) or re.search(r"\bno\s*$", txt[: m.start()]):
                    act = "hold" if op != "hold" else "switch"
                acts.append((m.start(), m.end(), act, m[0]))
        # Keep/restore action scopes over a nearby slot noun. With two conjuncts,
        # the more recent explicit action for that slot prevails.
        if not fields:
            if re.search(
                r"\b(?:undo|revert|restore|original|initial|start over|go back|put it back)\b",
                txt,
            ):
                ans.update(route="restore", date="restore")
            elif re.search(confirm, txt):
                for f in field:
                    ans.setdefault(f, "hold")
        for l, r, f in fields:
            nearby = []
            for a, b, ac, word in acts:
                d = max(l - b, a - r, 0)
                if d > 35:
                    continue
                if word in [
                    "this",
                    "that",
                    "now",
                    "latest",
                    "current",
                    "recent",
                ] and any(ac2 == "switch" for _, _, ac2, _ in acts):
                    continue
                if (
                    word in ["wrong", "mixed up"]
                    and f == "date"
                    and not re.search("other|different", txt)
                ):
                    continue
                nearby.append((d, {"restore": 0, "hold": 1, "switch": 2}[ac], -a, ac))
            if nearby:
                ans[f] = min(nearby)[3]
        if re.search(flip_route, txt) and not (
            ("date" in [f for _, _, f in fields] or re.search(r"\bdate[01]\b", txt))
            and not any(f == "route" for _, _, f in fields)
        ):
            if not re.search(
                r"\b(?:not|never|no)\s+(?:swap|flip|reverse|turn|go|change)", txt
            ):
                if ans.get("route") != "restore":
                    ans["route"] = "switch"
        if re.search(flip_date, txt) and not re.search(
            r"\b(?:not|never|no)\s+(?:change|switch|move|reschedule)", txt
        ):
            if ans.get("date") != "restore":
                ans["date"] = "switch"
    return ans


def update(options, initial, current, message, relative=True):
    s = mark(options, message)
    args = explicit(s)
    tags = lexical(s) if relative else {}
    new = 0
    decisions = {}
    for f, b in [("route", 2), ("date", 1)]:
        if f in args:
            val, act = args[f]
            new |= b * val
        else:
            act = tags.get(f, "carry")
            new |= {
                "restore": initial,
                "hold": current,
                "carry": current,
                "switch": current ^ b,
            }[act] & b
        decisions[f] = act
    return new, decisions
