"""Input schema, normalization, and stable artifact paths."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

WORDS = re.compile(r"\w+", re.UNICODE)
SPACES = re.compile(r"\s+")
MISSING = {"", "nan", "null", "none"}
LEGAL = {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
         "pvt", "private", "plc", "llp", "sarl", "sa"}
ALIASES = {
    "pvt": "private", "priv": "private", "ltd": "limited", "inc": "incorporated",
    "corp": "corporation", "rd": "road", "ave": "avenue", "blvd": "boulevard",
    "hwy": "highway", "ste": "suite", "apt": "apartment", "bldg": "building",
}


def clean(value: str | None) -> str:
    value = unicodedata.normalize("NFKC", value or "")
    value = SPACES.sub(" ", value).strip()
    return "" if value.casefold() in MISSING else value


def words(value: str) -> tuple[str, ...]:
    return tuple(WORDS.findall(clean(value).casefold()))


def normalized(value: str) -> str:
    return " ".join(ALIASES.get(word, word) for word in words(value))


def name_key(value: str) -> str:
    terms = [w for w in words(value) if w not in LEGAL]
    return " ".join(sorted(terms))


def numbers(value: str) -> tuple[str, ...]:
    return tuple(w for w in words(value) if w.isdecimal())


def partition_name(country: str, source: int) -> str:
    digest = hashlib.sha1(country.casefold().encode("utf-8")).hexdigest()[:12]
    return f"s{source}_{digest}"


@dataclass(slots=True)
class Record:
    entity_id: str
    name: str
    address: str
    country: str
    norm_name: str
    norm_address: str
    block_name: str
    name_numbers: tuple[str, ...]
    address_numbers: tuple[str, ...]

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Record":
        name, address, country = clean(row["business_name"]), clean(row["business_address"]), clean(row["country"])
        return cls(clean(row["entity_id"]), name, address, country,
                   normalized(name), normalized(address), name_key(name),
                   numbers(name), numbers(address))

    def text(self) -> str:
        fields = [f"Name: {self.name}"]
        if self.address:
            fields.append(f"Address: {self.address}")
        fields.append(f"Country: {self.country}")
        return " | ".join(fields)


def source_path(data_dir: Path, split: str, source: int) -> Path:
    return data_dir / split / f"{split}_source{source}.tsv"


def read_records(path: Path) -> Iterator[Record]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"entity_id", "business_name", "business_address", "country"}
        if set(reader.fieldnames or ()) != required:
            raise ValueError(f"Unexpected source columns in {path}: {reader.fieldnames}")
        for row in reader:
            yield Record.from_row(row)


def read_truth(data_dir: Path, selected: set[str]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    path = data_dir / "train" / "train_ground_truth.tsv"
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            sid = row["source1_entity_id"]
            if sid in selected:
                result[sid] = set(filter(None, row["matched_entity_ids"].split(",")))
    missing = selected - result.keys()
    if missing:
        raise ValueError(f"Ground truth missing {len(missing)} selected Source 1 IDs")
    return result


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
