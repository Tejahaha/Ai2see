import re
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, cast


class Query(TypedDict):
    id: object
    text: str


class Answer(TypedDict):
    id: object
    status: Literal["FOUND", "NOT_FOUND"]
    video_id: NotRequired[str]
    time_s: NotRequired[float]
    score: NotRequired[float]


Order = Literal["before", "after"]
Direction = Literal["left", "right", "up", "down"]


@dataclass(frozen=True)
class Condition:
    text: str
    order: Order
    gone: bool = False
    same_subject: bool = False
    onset: bool = False

    @property
    def definite_departure(self) -> bool:
        return bool(DEFINITE_SUBJECT.match(self.text) and DEPARTURE.search(self.text))


@dataclass(frozen=True)
class Request:
    main: str
    conditions: tuple[Condition, ...] = ()
    motion: bool = False
    direction: Direction | None = None
    text: str = ""  # The whole request, when it has conditions.


ORDER = re.compile(
    r"\b(?:(?:(?<!the )(?<!to )(?<!toward )(?<!towards )right|just|immediately|shortly|soon)\s+)?(?:(before|prior to)|(after(?!\s+(?:another|the other)\b)|as soon as|"
    r"once(?=\s+(?:the|a|an|some\w*|both|all|his|her|their|they|he|she|it)\b)))\s+(?=\w)", re.I,
)
COMMAND = r"(?:find|show|locate|identify|look for)"
LEAD = re.compile(rf"^{COMMAND}\s+", re.I)
LOCOMOTION = (
    r"walk(?:s|ing)?|run(?:s|ning)?|jog(?:s|ging)?|cross(?:es|ing)?|rid(?:e|es|ing)|"
    r"driv(?:e|es|ing)|mov(?:e|es|ing)|head(?:s|ing)?|roll(?:s|ing)?|cycl(?:e|es|ing)"
)
ACTION = (
    rf"{LOCOMOTION}|pass(?:es|ing)?|enter(?:s|ing)?|leav(?:e|es|ing)|approach(?:es|ing)?|"
    r"get(?:s|ting)? up|stand(?:s|ing)? up|reach(?:es|ing)?|bend(?:s|ing)?|turn(?:s|ing)?"
)
MOTION = re.compile(rf"\b(?:{ACTION})\b", re.I)
# "Walking to the left" is a direction. "Walking to the left of the truck" is a place.
VECTOR = re.compile(
    rf"\b(?:{LOCOMOTION})\s+(?:from\s+(?:the\s+)?(?:left|right)\s+)?(?:to (?:the )?|towards? the )?"
    r"(left|right|up|down)(?:wards?)?\b(?!\s+(?:side\s+)?of\b)", re.I,
)
PASSAGE = re.compile(r"\s+(?:the |a |an )?(?:hall(?:way)?|corridor|road|street|path|aisle|driveway|lane)\b", re.I)
SUBJECT_VERB = re.compile(
    rf"\s+(?:{ACTION}|standing|upright|seated|sitting|lying|kneeling|crouching|leaning|appears?|arriv(?:es|ed)|"
    r"is|are|was|were|has|have|had)\b", re.I,
)
OMITTED = re.compile(r"^(?:bending|crouching|leaning|kneeling|sitting|standing|walking|running|reaching|leaving|"
                     r"entering|turning|picking|putting|lifting|carrying|having|getting|crossing|arriving|"
                     r"riding|driving|moving|heading|rolling|jogging|cycling|passing)\b", re.I)
PRONOUN = re.compile(r"^(?:they|he|she|it)\s+", re.I)
GERUND = re.compile(r"^(?!(?:some|any|every|no)thing\b)\w{2,}ing\b", re.I)
GONE = re.compile(
    r"\s+(?:(?:is|are|was|were)\s+(?:gone|no longer (?:visible|there|in (?:view|sight|the frame))|"
    r"out of (?:the )?(?:view|sight|frame))|(?:has|have|had)\s+(?:gone(?: away)?|left|disappeared|departed|"
    r"driven (?:away|off))|disappear(?:s|ed)?|departs?|leaves?)$", re.I,
)
ARRIVES = re.compile(r"\b(?:(?:has|have|had)\s+)?arriv(?:es?|ed)\s+(at|by|in|on|near)\s+", re.I)
APPEARS = re.compile(
    r"\s+(?:(?:has|have|had)\s+)?(?:first\s+)?(?:appear(?:s|ed)?|arriv(?:es?|ed)|comes? into (?:view|frame|the frame))"
    r"(?=$|\s+(?:at|by|in|on|near|behind|beside|next to)\b)", re.I,
)
AGAIN = re.compile(r"\s+again\b", re.I)
DEICTIC = re.compile(
    r"\b(?:(to|at|from|by|near|towards?)\s+)?there\b(?!['’]s|\s+(?:is|are|was|were|will|would|has|have)\b)",
    re.I,
)
COORDINATE = re.compile(r"(?:(?:,\s+)?\band\s+)(?=(?:the|a|an|someone|somebody)\b)", re.I)
PREDICATE = re.compile(
    r"\s+(?:has|have|had|is|are|was|were|appears?|arrives?|leaves?|enters?|sits?|stands?|closes?|opens?|"
    r"walks?|runs?|crosses|passes|stops?|starts?|moves?|falls?|exits?|waits?)\b", re.I,
)
DEFINITE_SUBJECT = re.compile(r"^(?:the|this|that|these|those|his|her|their|its)\s+", re.I)
DEPARTURE = re.compile(
    rf"\b(?:(?:{LOCOMOTION}|walked|ran|drove|rode|moved)\s+away|"
    r"leav(?:e|es|ing)|left(?=\s+(?:the|a|an|his|her|their)\s)|"
    r"(?:exit|depart)(?:s|ed|ing)?)\b", re.I,
)


def coordinated_clauses(text: str) -> list[str]:
    parts = COORDINATE.split(text)
    if len(parts) > 1 and all(PREDICATE.search(part) for part in parts):
        return [part.strip() for part in parts]
    return [text]


def is_place_or_chase(body: str, condition: str) -> bool:
    """"Standing before the table" and "running after a dog" name a position or a chase, not an order of events."""
    return bool(re.search(rf"\b(?:{ACTION}|stand(?:s|ing)?|sit(?:s|ting)?|kneel(?:s|ing)?|chas(?:es?|ing))$", body, re.I)
                and re.match(r"^(?:the|an?|his|her|their)\s+(?:[\w-]+\s+)?[\w-]+$", condition, re.I)
                and not (PREDICATE.search(condition) or MOTION.search(condition) or GONE.search(condition)))


def order_of(marker: re.Match) -> Order:
    return "before" if marker[1] else "after"


def condition_parts(text: str, order: Order, main: str) -> list[Condition]:
    text = text.strip(" ,.!?")
    place = re.search(r"\b(?:towards?|at|near|beside|by)\s+((?:the|a|an)\s+[^,.]+)$", main, re.I)
    there = place or re.search(r".*\b(?:behind|from|to|past|along|across|through|in|on|inside|into)\s+((?:the|a|an)\s+[^,.]+)$", main, re.I)
    if there:
        text = DEICTIC.sub(lambda match: f"{match[1] or 'at'} {there[1]}", text)
    omitted = bool(OMITTED.match(text) or PRONOUN.match(text) or GERUND.match(text) and not PREDICATE.search(text))
    if omitted:
        subject = SUBJECT_VERB.split(AGAIN.sub("", LEAD.sub("", main)), maxsplit=1)[0]
        subject = re.split(r"\s+(?:on|at|near|behind|beside|by|next to|in front of)\s", subject, maxsplit=1)[0]
        action = PRONOUN.sub("", text)
        text = f"{subject} {action}"
        if place and not GONE.search(text) and not re.search(r"\b(?:at|near|beside|behind|on|in|inside|under|towards?|from|into|onto|through)\b", action, re.I):
            if not re.match(r"^(?:entering|leaving|approaching|exiting)\b", action, re.I):
                text += f" at {place[1]}"
    gone = GONE.search(text)
    if gone:
        entities = re.split(r"(?:,\s*)?\s+and\s+|,\s*", text[:gone.start()])
        return [Condition(entity.strip(), order, gone=True, same_subject=omitted) for entity in entities if entity.strip()]
    # Split coordinated clauses only when both express separate events.
    conditions = []
    for index, clause in enumerate(coordinated_clauses(text)):
        visible = ARRIVES.sub(lambda match: f"is {match[1]} ", clause)
        visible = APPEARS.sub("", visible)
        conditions.append(Condition(visible, order, same_subject=omitted and index == 0, onset=visible != clause))
    return conditions


def motion_features(text: str) -> tuple[bool, Direction | None]:
    direction = VECTOR.search(text)
    if direction and direction[1].lower() in {"up", "down"} and PASSAGE.match(text, direction.end()):
        direction = None
    return bool(MOTION.search(text)), cast(Direction, direction[1].lower()) if direction else None


def parse_request(text: str) -> Request:
    stripped = text.strip()
    markers = list(ORDER.finditer(stripped))
    if not markers:
        return Request(text)
    first = markers[0]
    if first.start() == 0:
        head = stripped[first.end():]
        split = re.search(rf"(?:[,;]\s*|\s+)(?={COMMAND}\s)", head, re.I) or re.search(r"[,;]\s*", head)
        if split is None:
            return Request(text)
        main = head[split.end():].strip(" ,.!?")
        if not main:
            return Request(text)
        initial = head[:split.start()]
        rest = list(ORDER.finditer(main))
        end = rest[0].start() if rest else len(main)
        body = main[:end].strip(" ,.!?")
        conditions = condition_parts(initial, order_of(first), body)
        for i, marker in enumerate(rest):
            until = rest[i + 1].start() if i + 1 < len(rest) else len(main)
            conditions.extend(condition_parts(main[marker.end():until], order_of(marker), body))
    else:
        body = stripped[:first.start()].strip(" ,.!?")
        if len(markers) == 1 and is_place_or_chase(body, stripped[first.end():].strip(" ,.!?")):
            return Request(text)
        conditions = []
        for i, marker in enumerate(markers):
            until = markers[i + 1].start() if i + 1 < len(markers) else len(stripped)
            conditions.extend(condition_parts(stripped[marker.end():until], order_of(marker), body))
    if not body or not conditions or not LEAD.sub("", body):
        return Request(text)
    motion, direction = motion_features(body)
    return Request(body, tuple(conditions), motion, direction, stripped)
