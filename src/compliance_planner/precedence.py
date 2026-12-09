"""Document precedence, loaded from the hand-verified documents/manifest.yaml."""

from dataclasses import dataclass
import datetime as dt
import pathlib

import yaml


@dataclass(frozen=True)
class Amendment:
    by: str
    scope: str


@dataclass(frozen=True)
class DocInfo:
    file: str
    issuer: str
    kind: str
    ref: str
    date: str
    title: str
    status: str
    superseded_by: str | None
    amended_by: tuple[Amendment, ...]
    subordinate_to: tuple[str, ...]
    note: str


class Manifest:
    def __init__(self, as_of: str, docs: dict[str, DocInfo]) -> None:
        self.as_of = as_of
        self.docs = docs

    def __contains__(self, file: str) -> bool:
        return file in self.docs

    def in_force(self, file: str) -> bool:
        """Not superseded: may be retrieved and cited (an 'uncertain' document included)."""
        return self.docs[file].status in {"in_force", "uncertain"}

    def uncertain(self, file: str) -> bool:
        return self.docs[file].status == "uncertain"

    def annotation(self, file: str) -> str:
        """One-line precedence note shown to the model next to each retrieved chunk."""
        d = self.docs[file]
        parts = [f"{d.issuer} {d.kind.replace('_', ' ')} dated {d.date}"]
        for a in d.amended_by:
            parts.append(f"amended by {a.by} ({a.scope}); the amending document prevails on conflict")
        if d.subordinate_to:
            parts.append(f"lower authority than {', '.join(d.subordinate_to)}")
        if d.status == "uncertain":
            parts.append(
                "STATUS UNCERTAIN: never prevails over an in-force circular or regulation; if a point "
                "rests on this document alone, say so in the answer"
            )
        if d.note:
            parts.append(d.note)
        return "; ".join(parts)


def load_manifest(path: str | pathlib.Path) -> Manifest:
    raw = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    as_of = raw["as_of"]
    docs: dict[str, DocInfo] = {}
    for e in raw["documents"]:
        status = e.get("status", "in_force")
        if status not in {"in_force", "uncertain", "superseded"}:
            raise ValueError(f"{e['file']}: unknown status {status!r}")
        docs[e["file"]] = DocInfo(
            file=e["file"],
            issuer=e["issuer"],
            kind=e["kind"],
            ref=e.get("ref", ""),
            date=str(e["date"]),
            title=e["title"],
            status=status,
            superseded_by=e.get("superseded_by"),
            amended_by=tuple(Amendment(a["file"], a["scope"]) for a in e.get("amended_by", [])),
            subordinate_to=tuple(e.get("subordinate_to", [])),
            note=e.get("note", ""),
        )

    for d in docs.values():
        refs = [a.by for a in d.amended_by] + list(d.subordinate_to)
        if d.superseded_by:
            refs.append(d.superseded_by)
        for ref in refs:
            if ref not in docs:
                raise ValueError(f"{d.file}: references unknown document {ref}")
        if (d.status == "superseded") != bool(d.superseded_by):
            raise ValueError(f"{d.file}: status 'superseded' and superseded_by must go together")
    return Manifest(as_of=as_of.isoformat() if isinstance(as_of, dt.date) else str(as_of), docs=docs)
