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


ORDER = re.compile(r"\b(?:(?:right|just|immediately|shortly)\s+)?(before|after)\s+(?=\w)", re.I)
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
VECTOR = re.compile(rf"\b(?:{LOCOMOTION})\s+(?:to the |towards? the )?(left|right|up|down)\b", re.I)
PASSAGE = re.compile(r"\s+(?:the |a |an )?(?:hall(?:way)?|corridor|road|street|path|aisle|driveway|lane)\b", re.I)
SUBJECT_VERB = re.compile(
    rf"\s+(?:{ACTION}|standing|upright|seated|sitting|appears?|arriv(?:es|ed)|"
    r"is|are|was|were|has|have|had)\b", re.I,
)
OMITTED = re.compile(r"^(?:bending|crouching|leaning|kneeling|sitting|standing|walking|running|reaching|leaving|"
                     r"entering|turning|picking|putting|lifting|carrying|having|getting|crossing|arriving|"
                     r"riding|driving|moving|heading|rolling|jogging|cycling|passing)\b", re.I)
PRONOUN = re.compile(r"^(?:they|he|she|it)\s+", re.I)
GONE = re.compile(r"\s+(?:is|are|was|were)\s+(?:gone|no longer visible|out of (?:the )?(?:view|frame))$", re.I)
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


def condition_parts(text: str, order: Order, main: str) -> list[Condition]:
    text = text.strip(" ,.!?")
    place = re.search(r"\b(?:towards?|at|near|beside|by)\s+((?:the|a|an)\s+[^,.]+)$", main, re.I)
    if place:
        text = DEICTIC.sub(lambda match: f"{match[1] or 'at'} {place[1]}", text)
    omitted = bool(OMITTED.match(text) or PRONOUN.match(text))
    if omitted:
        subject = SUBJECT_VERB.split(LEAD.sub("", main), maxsplit=1)[0]
        action = PRONOUN.sub("", text)
        text = f"{subject} {action}"
        if place and not GONE.search(text) and not re.search(r"\b(?:at|near|beside|towards?|from|into|onto|through)\b", action, re.I):
            if not re.match(r"^(?:entering|leaving|approaching|exiting)\b", action, re.I):
                text += f" at {place[1]}"
    gone = GONE.search(text)
    if gone:
        entities = re.split(r"(?:,\s*)?\s+and\s+|,\s*", text[:gone.start()])
        return [Condition(entity.strip(), order, gone=True, same_subject=omitted) for entity in entities if entity.strip()]
    # Split coordinated clauses only when both express separate events.
    conditions = []
    for index, clause in enumerate(coordinated_clauses(text)):
        visible = re.sub(r"\s+(?:first\s+)?appears?$", "", clause, flags=re.I)
        visible = re.sub(r"\b(?:has |had )?arriv(?:es|ed)\s+(?:at|by)\b", "is at", visible, flags=re.I)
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
        conditions = condition_parts(initial, cast(Order, first[1].lower()), body)
        for i, marker in enumerate(rest):
            until = rest[i + 1].start() if i + 1 < len(rest) else len(main)
            conditions.extend(condition_parts(main[marker.end():until], cast(Order, marker[1].lower()), body))
    else:
        body = stripped[:first.start()].strip(" ,.!?")
        conditions = []
        for i, marker in enumerate(markers):
            until = markers[i + 1].start() if i + 1 < len(markers) else len(stripped)
            conditions.extend(condition_parts(stripped[marker.end():until], cast(Order, marker[1].lower()), body))
    if not body or not conditions or not LEAD.sub("", body):
        return Request(text)
    motion, direction = motion_features(body)
    return Request(body, tuple(conditions), motion, direction)
