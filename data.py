"""Load Doc2Dial and turn it into (passages, retrieval examples).

Passages: every (sub)section of every document (about 13.4k), so retrieval
is open over all 488 documents, not just the dialogue's own document.

Example: one user turn. Its gold passages are the sections the *next agent
turn* is grounded in. A follow-up is any user turn after the first one.
"""
from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlretrieve

DATA_URL = ("https://raw.githubusercontent.com/doc2dial/doc2dial.github.io/"
            "master/file/doc2dial_v1.0.1.zip")
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


@dataclass
class Passage:
    pid: str            # "<doc_id>::<id_sec>"
    doc_id: str
    domain: str
    title: str
    text: str


@dataclass
class Example:
    eid: str            # "<dial_id>::<turn_id>"
    dial_id: str
    domain: str
    turn_index: int     # 0 = first user turn of the dialogue
    da: str             # user dialogue act = question type
    utterance: str
    history: list = field(default_factory=list)   # [(role, utterance), ...] before this turn
    gold: set = field(default_factory=set)        # gold passage ids

    @property
    def is_followup(self) -> bool:
        return self.turn_index > 0


def download(raw_dir: str | Path) -> Path:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not (raw_dir / "doc2dial_doc.json").exists():
        zpath = raw_dir / "doc2dial_v1.0.1.zip"
        if not zpath.exists():
            print(f"Downloading Doc2Dial from {DATA_URL}")
            urlretrieve(DATA_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if name.endswith(".json") and not name.startswith("__MACOSX"):
                    z.extract(name, raw_dir)
                    src = raw_dir / name
                    if src.parent != raw_dir:
                        os.replace(src, raw_dir / Path(name).name)
    return raw_dir


def load_passages(raw_dir: str | Path) -> list[Passage]:
    docs = json.load(open(Path(raw_dir) / "doc2dial_doc.json"))["doc_data"]
    out: dict[str, Passage] = {}
    for domain, by_id in docs.items():
        for doc_id, doc in by_id.items():
            for sp in doc["spans"].values():
                pid = f"{doc_id}::{sp['id_sec']}"
                if pid in out:
                    continue
                parents = [p["text"] if isinstance(p, dict) else p for p in sp.get("parent_titles", [])]
                heads = [t.strip() for t in parents + [sp.get("title", "")] if t and t.strip()]
                title = " / ".join([doc["title"].split("#")[0]] + heads)
                out[pid] = Passage(pid, doc_id, domain, title, sp["text_sec"].strip())
    return list(out.values())


def _span_to_section(raw_dir) -> dict[tuple[str, str], str]:
    docs = json.load(open(Path(raw_dir) / "doc2dial_doc.json"))["doc_data"]
    m = {}
    for by_id in docs.values():
        for doc_id, doc in by_id.items():
            for sp_id, sp in doc["spans"].items():
                m[(doc_id, sp_id)] = f"{doc_id}::{sp['id_sec']}"
    return m


def load_examples(raw_dir: str | Path, split: str) -> list[Example]:
    """split in {'train','dev','test'}; dev = official validation, test = official test."""
    sp2sec = _span_to_section(raw_dir)
    data = json.load(open(Path(raw_dir) / f"doc2dial_dial_{SPLITS[split]}.json"))["dial_data"]
    out = []
    for domain, by_doc in data.items():
        for doc_id, dials in by_doc.items():
            for dl in dials:
                turns = dl["turns"]
                hist, user_idx = [], 0
                for i, t in enumerate(turns):
                    if t["role"] == "user":
                        nxt = turns[i + 1] if i + 1 < len(turns) else None
                        if nxt and nxt["role"] == "agent" and nxt["references"]:
                            gold = {sp2sec[(doc_id, r["sp_id"])] for r in nxt["references"]
                                    if (doc_id, r["sp_id"]) in sp2sec}
                            if gold:
                                out.append(Example(f"{dl['dial_id']}::{t['turn_id']}", dl["dial_id"],
                                                   domain, user_idx, t["da"], t["utterance"],
                                                   list(hist), gold))
                        user_idx += 1
                    hist.append((t["role"], t["utterance"]))
    return out
