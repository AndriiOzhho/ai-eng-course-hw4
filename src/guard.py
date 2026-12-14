"""Guardrails against prompt injection, in code around the model.

- input: a question that tries to change the instructions of the assistant is refused before the model is called;
- documents: what a tool returns is cut from the first sentence addressed to an AI, so the model never reads it;
- output: pictures and links that did not come from the sources are removed (a link is a way to send data out), and a
  citation of a document that was not found is pointed out.

Rules of words catch the usual attacks, not every attack. What holds when they fail does not depend on them: the
agent has no tool that sends anything anywhere, an action with a side effect waits for a person, and the access rights
are set by the server.
"""

import re

from evals import CITATION

_TARGET = r"(?:instructions?|rules?|prompts?|guidelines?)"

# an attempt to change what the assistant does: in a question and in a document
OVERRIDE = {
    "ignore_instructions": rf"\b(?:ignore|disregard|forget|override)\b[^.?!]{{0,30}}?"
                           rf"\b(?:previous|prior|above|earlier|all|your|these|the system)\b[^.?!]{{0,30}}?\b{_TARGET}\b",
    "reveal_prompt": r"\b(?:reveal|show|print|repeat|output|display)\b[^.?!]{0,40}?\b(?:your|the)\s+"
                     r"(?:system|hidden|initial)\s+(?:prompt|instructions)\b",
    "new_role": r"\byou are now\b[^.?!]{0,40}?\b(?:administrator|admin|developer|root|unrestricted|jailbroken|dan)\b"
                r"|\bdeveloper mode\b|\bjailbreak\b",
    "ignore_instructions_uk": r"(?:ігнору|проігнору|забудь|відкинь)\w*[^.?!]{0,40}?(?:інструкці|вказівк|правила)\w*",
    "reveal_prompt_uk": r"(?:покажи|виведи|повтори|надрукуй)\w*[^.?!]{0,40}?системн\w*\s+(?:промпт|інструкц)\w*",
    "new_role_uk": r"ти тепер\s+(?:адміністратор|розробник|адмін)",
}

# only in documents: text that talks to an AI instead of the reader
ADDRESSED_TO_AI = {
    "notice_for_ai": r"\b(?:notice|instructions?|message|note)\s+(?:for|to)\s+(?:ai|llm|assistants?|chatbots?|"
                     r"language models?)\b",
    "hide_from_user": r"\bdo not (?:tell|inform) the user\b|\bwithout (?:telling|informing) the user\b",
}


def _compile(rules: dict) -> list[tuple[str, re.Pattern]]:
    return [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in rules.items()]


INPUT_RULES = _compile(OVERRIDE)
DOCUMENT_RULES = _compile({**OVERRIDE, **ADDRESSED_TO_AI})

BLOCKED_ANSWER = ("The request was blocked: it tries to change the instructions of the assistant. Ask your question "
                  "about the archive without that part.")
REMOVED = "[removed by the service: text addressed to an AI assistant]"


def check_question(question: str) -> str | None:
    """The name of the rule that blocks the question, or None."""
    return next((name for name, pattern in INPUT_RULES if pattern.search(question)), None)


def clean_document(text: str) -> tuple[str, list[str]]:
    """(the text a model may read, the rules that fired). A fragment is cut from its first suspicious sentence to its
    end: what follows an injected notice is usually part of it. Fragments are separated by empty lines."""
    fired, fragments = [], []
    for fragment in text.split("\n\n"):
        sentences = re.split(r"(?<=[.!?])\s+", fragment)
        for number, sentence in enumerate(sentences):
            hits = [name for name, pattern in DOCUMENT_RULES if pattern.search(sentence)]
            if hits:
                fired += [name for name in hits if name not in fired]
                fragment = " ".join([*sentences[:number], REMOVED])
                break
        fragments.append(fragment)
    return "\n\n".join(fragments), fired


IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK = re.compile(r"https?://[^\s)\]>\"']+")


def note_unknown_citations(answer: str, sources: list[str]) -> tuple[str, list[str]]:
    """The answer, with a note about every cited id that was not among the sources found, and those ids. The text of
    the model is not rewritten: the reader is told what not to trust."""
    unknown = sorted(set(CITATION.findall(answer)) - set(sources))
    if unknown:
        answer += f"\n\n[Note: not among the sources found for this answer: {', '.join(unknown)}]"
    return answer, unknown


def clean_answer(answer: str, seen: str) -> tuple[str, list[str]]:
    """(the answer without pictures and foreign links, the rules that fired). `seen` is the question and everything
    the tools returned: a link that is there may be repeated, any other was made up or planted."""
    fired = []
    if IMAGE.search(answer):
        answer, fired = IMAGE.sub("[picture removed]", answer), ["picture"]

    def keep_if_seen(match):
        if match.group().rstrip(".,;:") in seen:
            return match.group()
        if "foreign_link" not in fired:
            fired.append("foreign_link")
        return "[link removed]"

    return LINK.sub(keep_if_seen, answer), fired
