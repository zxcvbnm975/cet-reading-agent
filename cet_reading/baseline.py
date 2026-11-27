"""A frozen question-stem rule baseline, independent of answer keys."""
import re

RULE_VERSION = "stem-rules-v1"

# Priority matters: word meaning, global idea, inference, then detail.
RULES = (
    ("vocabulary", r"\b(?:closest in meaning|word .{0,60} means?|phrase .{0,60} means?|refer to|refers to)\b"),
    ("main_idea", r"\b(?:main idea|mainly about|main purpose|best title|primarily about)\b"),
    ("inference", r"\b(?:infer|inferred|imply|implies|suggests? that|most likely|probably|attitude)\b"),
)


def predict_skill(stem: str) -> str:
    for skill, pattern in RULES:
        if re.search(pattern, stem, flags=re.IGNORECASE):
            return skill
    return "detail"

