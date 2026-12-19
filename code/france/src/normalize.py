"""Normalized views of each record. They feed features; they never decide a match on their own."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from functools import cached_property
from anyascii import anyascii

LEGAL = frozenset("inc incorporated corp corporation co company llc llp lp ltd limited pvt private plc gmbh sarl sas sasu sa eurl sci societe entreprise enterprises enterprise".split())
STOP = LEGAL | frozenset("the and of de du des la le les et a an aux au d l m s ms mr".split())
ADDR_MAP = dict(road="rd", street="st", avenue="ave", boulevard="blvd", drive="dr",
                lane="ln", highway="hwy", apartment="apt", apartments="apt", suite="ste",
                floor="fl", building="bldg", north="n", south="s", east="e", west="w",
                route="rte", place="pl", impasse="imp", chemin="chem", allee="all")
ADDR_STOP = frozenset("near opposite opp behind beside landmark next to at no number plot kh khasra unit apt ste fl bldg rd st ave blvd dr ln hwy n s e w pin pincode zip code".split())
ALIASES = {"name": {}, "address": {}}
ALIAS_RE = {}


def set_aliases(mapping):
    global ALIASES, ALIAS_RE
    ALIASES = mapping or {"name": {}, "address": {}}
    ALIAS_RE = {field:re.compile(r"(?<!\w)(?:"+"|".join(re.escape(k) for k in sorted(values,key=len,reverse=True))+r")(?!\w)")
                for field,values in ALIASES.items() if values}


def alias_view(text, field):
    regex=ALIAS_RE.get(field)
    return regex.sub(lambda m:ALIASES[field][m.group(0)],text) if regex else text


@lru_cache(maxsize=20000)
def compact_name(text):
    text=re.sub(r"(?:https?://|www\.)", "", text.lower())
    text=re.sub(r"\.(?:com|in|net|org|co|fr)\b", "", text)
    return "".join(core(text).split())


@lru_cache(maxsize=20000)
def ocr_view(text):
    table=str.maketrans({"0":"o","1":"l","3":"e","4":"a","5":"s","7":"t","8":"b"})
    return " ".join(t.translate(table) if any(c.isalpha() for c in t) else t for t in text.split())


@lru_cache(maxsize=20000)
def script_family(text):
    if text.isascii():
        return frozenset({'LATIN'}) if re.search(r'[A-Za-z]',text) else frozenset()
    scripts=set()
    for char in text:
        if char.isalpha():
            name=unicodedata.name(char,"")
            scripts.add(name.split()[0] if name else "UNKNOWN")
    return frozenset(scripts)


@lru_cache(maxsize=100000)
def latin(text):
    return anyascii(text).lower()


def norm(text):
    text = latin(text).replace("&", " and ").replace("'", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def native(text):
    # Preserve Indic combining marks. ASCII stripping would erase the name.
    if text.isascii():
        return ' '.join(re.findall(r'[a-z0-9]+',text.casefold()))
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() or unicodedata.category(c).startswith("M") else " " for c in text).split())


def core(text):
    words = norm(text).split()
    return " ".join(w for w in words if w not in STOP) or " ".join(words)


def address(text):
    return " ".join(ADDR_MAP.get(w, w) for w in norm(text).split())


def skeleton(text):
    # A soft retrieval/feature view for transliteration and vowel noise.
    text = re.sub(r"(.)\1+", r"\1", text.replace("ph", "f").replace("sh", "s"))
    return re.sub(r"[aeiou\s]", "", text)


def grams(text):
    words = core(text).split()
    return sorted({w[i:i + 3] for w in words for i in range(max(0, len(w) - 2))})


@dataclass(frozen=True)
class Record:
    id: str
    name: str
    addr: str
    country: str
    n: str
    c: str
    a: str
    native_name: str
    numbers: frozenset
    longnums: frozenset
    name_tokens: frozenset
    addr_tokens: frozenset
    skel: str
    acronym: str
    alias_name: str
    alias_addr: str

    @cached_property
    def feature_views(self):
        content=frozenset(t for t in self.addr_tokens if t not in ADDR_STOP and not t.isdigit())
        return (frozenset(n for n in self.numbers if len(n)<5),content,
                ' '.join(sorted(content)),re.sub(r'\d+','#',self.a),self.c.replace(' ',''))


def record(row):
    name, addr = row["business_name"], row["business_address"]
    n=norm(name)
    words=n.split()
    c=' '.join(w for w in words if w not in STOP) or ' '.join(words)
    a=address(addr)
    numbers = frozenset(str(int(x)) for x in re.findall(r"\d+", a))
    alias_name,alias_addr=alias_view(c,"name"),alias_view(a,"address")
    return Record(row["entity_id"], name, addr, row["country"].strip().casefold(),
                  n, c, a, native(name), numbers,
                  frozenset(x for x in numbers if len(x) in (5, 6)),
                  frozenset(c.split()), frozenset(a.split()), skeleton(c),
                  "".join(w[0] for w in c.split() if w),alias_name,alias_addr)


def fts_tokens(r):
    # Prefix fields into a single vocabulary; every token is safe ASCII.
    nt = ["n" + w for w in r.name_tokens | frozenset(r.alias_name.split()) | frozenset(ocr_view(r.c).split())]
    at = ["a" + w for w in r.addr_tokens | frozenset(r.alias_addr.split()) | r.numbers]
    gt = ["g" + w for w in grams(r.name)]
    pt = ["p" + skeleton(w) for w in r.name_tokens if len(skeleton(w)) >= 3]
    return " ".join(sorted(set(nt + at + gt + pt)))
