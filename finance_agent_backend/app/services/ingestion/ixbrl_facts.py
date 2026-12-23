"""Every iXBRL-tagged number of a filing, read as a fact with its context, unit and place in the filing.

An inline-XBRL 10-K tags each number it prints (`ix:nonFraction`) with a concept, a context (the period, and the
dimension members such as a segment or a share class), a unit, a scale, a sign and a display format. The contexts and
units sit in the hidden header (`ix:header`), with the hidden facts (tagged values the filing does not print).

A fact keeps where it sits: the position of its table among the document's tables, in the order the ingestion parser
sees them (both read the same tree, `parsed_body`), and the printed label of its row. The concept alone is ambiguous (a
company may tag net sales and total revenues with two concepts, or a note figure with the balance-sheet concept); the
table and the row say which printed line it is.

A number whose format this reader does not know is kept with no value and counted, never guessed.

A filing also names, in tagged text it does not print, the balance-sheet line that holds an amount a note gives (the
finance leases due within a year sit in "short-term debt"): `line_names`.
"""

import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

HEADER = re.compile(r"<ix:header>.*?</ix:header>", re.DOTALL | re.IGNORECASE)
_ZERO_WORDS = {"no", "none", "nil", "zero"}
_UNITS = {word: n for n, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {word: 10 * n for n, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_SCALES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9}
_DOT_DECIMAL = {"", "num-dot-decimal", "numdotdecimal", "num-dot-decimal-apos", "numcommadot", "numspacedot"}
_COMMA_DECIMAL = {"num-comma-decimal", "numcommadecimal", "numdotcomma", "numspacecomma"}
_ZERO_FORMATS = {"fixed-zero", "fixedzero", "zerodash", "numzerodash"}
# "FinanceLeaseLiabilityCurrent" + this suffix: the balance-sheet line(s) that amount is in, as concept URLs
_LINE_NAME = re.compile(r'<ix:nonNumeric\b[^>]*\bname="[^"]+StatementOfFinancialPositionExtensible(?:List|Enumeration)"'
                        r'.*?</ix:nonNumeric>', re.DOTALL | re.IGNORECASE)
_LINE_NAME_SUFFIX = re.compile(r"StatementOfFinancialPositionExtensible(?:List|Enumeration)$")
_WORD_FORMATS = {"numwordsen", "num-words-en"}


@dataclass(frozen=True)
class Context:
    id: str
    start: Optional[str]  # YYYY-MM-DD for a duration, None for an instant
    end: Optional[str]  # the instant, or the duration's end
    dimensions: Dict[str, str] = field(default_factory=dict)  # axis -> member (typed members: their text)


@dataclass(frozen=True)
class Fact:
    concept: str  # with its prefix, e.g. us-gaap:Revenues
    context_id: str
    unit_id: str
    value: Optional[float]  # scaled and signed; None when nil or unreadable
    text: str  # as printed
    decimals: Optional[int]  # None for INF or absent
    scale: int
    negated: bool  # sign="-": the printed number is shown without its minus
    fact_format: str  # the display format's local name ("" when none)
    fact_id: str
    hidden: bool  # in ix:hidden (tagged, not printed)
    table_index: Optional[int]  # position of its table among the body's tables; None outside a table
    row_label: str  # the printed label of its table row; "" outside a table
    nil: bool = False
    unreadable: bool = False  # a format this reader does not know: no value


@dataclass(frozen=True)
class LineName:
    concept: str  # the amount's concept, e.g. us-gaap:FinanceLeaseLiabilityCurrent
    context_id: str
    lines: Tuple[str, ...]  # the balance-sheet lines that hold it, concept names without their prefix


@dataclass
class FilingFacts:
    contexts: Dict[str, Context]
    units: Dict[str, str]  # unit id -> measure, "iso4217:USD" or "iso4217:USD/xbrli:shares"
    facts: List[Fact]
    line_names: List[LineName] = field(default_factory=list)

    @property
    def unreadable(self) -> List[Fact]:
        return [fact for fact in self.facts if fact.unreadable]


def _local(name: Optional[str]) -> str:
    return (name or "").split(":")[-1].lower()


def _named(root: Tag, local: str) -> List[Tag]:
    return root.find_all(lambda tag: tag.name is not None and _local(tag.name) == local)


def _first_text(root: Tag, local: str) -> Optional[str]:
    found = _named(root, local)
    return " ".join(found[0].get_text(" ", strip=True).split()) if found else None


def _attr(tag: Tag, name: str) -> str:
    """An attribute by name, case-insensitive (the HTML parser lowercases them; an XML reading keeps them)."""
    wanted = name.lower()
    for key, value in tag.attrs.items():
        if key.lower() == wanted:
            return value if isinstance(value, str) else " ".join(value)
    return ""


def _contexts(header: Tag) -> Dict[str, Context]:
    contexts = {}
    for element in _named(header, "context"):
        dimensions = {}
        for member in _named(element, "explicitmember") + _named(element, "typedmember"):
            dimensions[_attr(member, "dimension")] = " ".join(member.get_text(" ", strip=True).split())
        instant = _first_text(element, "instant")
        context_id = _attr(element, "id")
        contexts[context_id] = Context(context_id, None if instant else _first_text(element, "startdate"),
                                       instant or _first_text(element, "enddate"), dimensions)
    return contexts


def _units(header: Tag) -> Dict[str, str]:
    units = {}
    for element in _named(header, "unit"):
        numerator, denominator = _named(element, "unitnumerator"), _named(element, "unitdenominator")
        if numerator and denominator:
            units[_attr(element, "id")] = f"{_first_text(numerator[0], 'measure')}/{_first_text(denominator[0], 'measure')}"
        else:
            units[_attr(element, "id")] = _first_text(element, "measure") or ""
    return units


def _words(text: str) -> Optional[float]:
    """An English number in words ("two", "twenty-one", "one hundred five", "no"); None when it is not one."""
    words = [word for word in re.split(r"[\s-]+", text.strip().lower()) if word and word != "and"]
    if not words:
        return None
    if len(words) == 1 and words[0] in _ZERO_WORDS:
        return 0.0
    total = current = 0
    for word in words:
        if word in _UNITS:
            current += _UNITS[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = (current or 1) * 100
        elif word in _SCALES:
            total += (current or 1) * _SCALES[word]
            current = 0
        else:
            return None
    return float(total + current)


def _number(text: str, fact_format: str) -> Optional[float]:
    """The printed number in its display format (no scale, no sign); None when the format is unknown or unreadable."""
    if fact_format in _ZERO_FORMATS:
        return 0.0
    if fact_format in _WORD_FORMATS:
        return _words(text)
    if fact_format in _DOT_DECIMAL:
        digits = re.sub(r"[^0-9.]", "", text)
    elif fact_format in _COMMA_DECIMAL:
        digits = re.sub(r"[^0-9,]", "", text).replace(",", ".")
    else:
        return None
    if not re.search(r"[0-9]", digits) or digits.count(".") > 1:
        return None
    return float(digits)


def _row_label(fact: Tag) -> str:
    row = fact.find_parent("tr")
    if row is None:
        return ""
    for cell in row.find_all(["td", "th"]):
        if _named(cell, "nonfraction"):
            continue
        text = " ".join(cell.get_text(" ", strip=True).split())
        if re.search(r"[A-Za-z]", text):
            return text
    return ""


def _fact(tag: Tag, hidden: bool, table_index: Optional[int]) -> Fact:
    fact_format = _local(_attr(tag, "format"))
    text = tag.get_text("", strip=True)
    nil = _attr(tag, "xsi:nil").lower() == "true"
    scale = int(_attr(tag, "scale") or 0)
    decimals_text = _attr(tag, "decimals")
    decimals = int(decimals_text) if re.fullmatch(r"-?\d+", decimals_text or "") else None
    negated = _attr(tag, "sign") == "-"
    number = None if nil else _number(text, fact_format)
    value = None if number is None else (-1 if negated else 1) * number * 10 ** scale
    return Fact(
        concept=_attr(tag, "name"), context_id=_attr(tag, "contextref"), unit_id=_attr(tag, "unitref"),
        value=value, text=text, decimals=decimals, scale=scale, negated=negated, fact_format=fact_format,
        fact_id=_attr(tag, "id"), hidden=hidden, table_index=table_index,
        row_label="" if table_index is None else _row_label(tag), nil=nil, unreadable=not nil and number is None,
    )


def header_facts(html: str) -> Tuple[Dict[str, Context], Dict[str, str], List[Fact]]:
    """The contexts, units and hidden facts the filing's `ix:header` holds (empty when it has none)."""
    contexts: Dict[str, Context] = {}
    units: Dict[str, str] = {}
    hidden: List[Fact] = []
    for block in HEADER.findall(html):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
            header = BeautifulSoup(block, "lxml")
        contexts.update(_contexts(header))
        units.update(_units(header))
        hidden.extend(_fact(tag, True, None) for tag in _named(header, "nonfraction"))
    return contexts, units, hidden


def body_facts(soup: Tag) -> List[Fact]:
    """The printed facts of a parsed body, each with its table position (`soup.find_all("table")` order) and row."""
    tables = {id(table): index for index, table in enumerate(soup.find_all("table"))}
    facts = []
    for tag in _named(soup, "nonfraction"):
        table = tag.find_parent("table")
        facts.append(_fact(tag, False, None if table is None else tables[id(table)]))
    return facts


def line_names(html: str) -> List[LineName]:
    """Every balance-sheet line name the filing tags for an amount."""
    found = []
    for block in _LINE_NAME.findall(html):
        tag = BeautifulSoup(block, "html.parser").find()
        lines = tuple(dict.fromkeys(url.rsplit("#", 1)[1] for url in tag.get_text(" ").split() if "#" in url))
        if lines:
            found.append(LineName(_LINE_NAME_SUFFIX.sub("", _attr(tag, "name")), _attr(tag, "contextref"), lines))
    return found


def parsed_body(html: str, parser: str = "lxml") -> BeautifulSoup:
    """The tree the ingestion parser reads: the filing with its `ix:header` removed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        return BeautifulSoup(HEADER.sub("", html), parser)


def read_filing_facts(html: str, parser: str = "lxml") -> FilingFacts:
    """Every tagged number of the filing: the header's hidden facts, then the printed ones in reading order."""
    contexts, units, hidden = header_facts(html)
    return FilingFacts(contexts, units, hidden + body_facts(parsed_body(html, parser)), line_names(html))
