"""Masking of personal data: own rules, including the Ukrainian phone, tax number and passport that ready libraries
do not know.

The question is masked before anything else sees it: the model, the trace, the log, the cache and the notes get
"<PHONE>" instead of the number. No mapping back is kept, so there is nothing to leak.

Only identifiers with a fixed form are found. Names and addresses are not: it takes a language model to find them,
and the names of the historical people of the case are what this research is about.
"""

import re

PHONE_UA = r"(?<!\w)(?:\+?38[\s\-]?)?\(?0\d{2}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"
PHONE_INTERNATIONAL = r"(?<!\w)\+\d{1,3}[\s\-]?\(?\d{2,4}\)?(?:[\s\-]?\d{2,4}){2,4}(?!\d)"

# the order matters: a longer number is taken before a shorter one inside it
RULES = [
    ("email", "<EMAIL>", re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")),
    ("iban", "<IBAN>", re.compile(r"(?<!\w)UA\d{2}(?:[\s]?\d){25}(?!\d)")),
    ("card", "<CARD>", re.compile(r"(?<!\d)\d(?:[ \-]?\d){12,18}(?!\d)")),
    ("phone", "<PHONE>", re.compile(f"{PHONE_UA}|{PHONE_INTERNATIONAL}")),
    ("tax_id", "<TAXID>", re.compile(r"(?<![\w/.])\d{10}(?!\w)")),             # Ukrainian ІПН / РНОКПП
    ("passport", "<PASSPORT>", re.compile(r"(?<!\w)[А-ЯІЇЄҐ]{2}\s?\d{6}(?!\d)")),
]


def luhn(number: str) -> bool:
    """The check digit of a payment card: it keeps long numbers that are not cards."""
    digits = [int(c) for c in number if c.isdigit()][::-1]
    return sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits)) % 10 == 0


def mask(text: str) -> tuple[str, list[str]]:
    """(the text with placeholders, the kinds of data found). The values themselves are not returned."""
    found = set()
    for kind, placeholder, pattern in RULES:
        def replace(match, kind=kind, placeholder=placeholder):
            if kind == "card" and not luhn(match.group()):
                return match.group()
            found.add(kind)
            return placeholder

        text = pattern.sub(replace, text)
    return text, sorted(found)
