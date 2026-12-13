"""Document precedence, loaded from the hand-verified documents/manifest.yaml."""

from dataclasses import dataclass, replace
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
        """Not yet superseded as of `self.as_of` and already issued by `self.as_of`."""
        d = self.docs[file]
        if d.date > self.as_of or d.status not in {"in_force", "uncertain", "superseded"}:
            return False
        if d.status == "superseded":
            return bool(d.superseded_by and self.docs[d.superseded_by].date > self.as_of)
        return True

    def uncertain(self, file: str) -> bool:
        return self.docs[file].status == "uncertain"

    def annotation(self, file: str) -> str:
        """One-line precedence note shown to the model next to each retrieved chunk."""
        d = self.docs[file]
        parts = [f"{d.issuer} {d.kind.replace('_', ' ')} dated {d.date}"]
        for a in d.amended_by:
            if self.in_force(a.by):
                parts.append(f"amended by {a.by} ({a.scope}); the amending document prevails on conflict")
        for sub in d.subordinate_to:
            if self.docs[sub].date <= self.as_of:
                parts.append(f"lower authority than {sub}")
        if d.status == "uncertain":
            parts.append(
                "STATUS UNCERTAIN: never prevails over an in-force circular or regulation; if a point "
                "rests on this document alone, say so in the answer"
            )
        if d.note:
            parts.append(d.note)
        return "; ".join(parts)

    def _name(self, file: str) -> str:
        d = self.docs[file]
        return f"{d.issuer} {d.kind.replace('_', ' ')} {d.ref} dated {d.date}"

    def relied_on(self, file: str) -> str | None:
        """Sentence naming what `file` replaces or amends, for answers that cite it."""
        if not self.in_force(file):
            return None
        parts = [f"replaces {self._name(e.file)}" for e in self.docs.values() if e.superseded_by == file]
        parts += [
            f"amends {self._name(e.file)} ({a.scope})" for e in self.docs.values() for a in e.amended_by if a.by == file
        ]
        if not parts:
            return None
        return f"Relied on {self._name(file)}, which {' and '.join(parts)}; it prevails where they differ."


def load_manifest(path: str | pathlib.Path, as_of_date: str | None = None) -> Manifest:
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"manifest not found at {p}; check MANIFEST_PATH / DOCUMENTS_DIR")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in manifest {p}: {exc}") from exc
    if not isinstance(raw, dict) or "as_of" not in raw or not isinstance(raw.get("documents"), list):
        raise ValueError(f"manifest {p} must define 'as_of' and a 'documents' list")
    as_of = as_of_date or (raw["as_of"].isoformat() if isinstance(raw["as_of"], dt.date) else str(raw["as_of"]))
    try:
        as_of = dt.datetime.strptime(as_of, "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise ValueError(f"manifest {p}: invalid as_of date {as_of!r} (expected YYYY-MM-DD)") from exc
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

    for e in raw["documents"]:
        for src in e.get("reproduces", []):
            if src not in docs:
                raise ValueError(f"{e['file']}: reproduces unknown document {src}")
        docs[e["file"]] = _with_inherited_amendments(docs[e["file"]], e.get("reproduces", []), docs)

    for d in docs.values():
        refs = [a.by for a in d.amended_by] + list(d.subordinate_to)
        if d.superseded_by:
            refs.append(d.superseded_by)
        for ref in refs:
            if ref not in docs:
                raise ValueError(f"{d.file}: references unknown document {ref}")
        if (d.status == "superseded") != bool(d.superseded_by):
            raise ValueError(f"{d.file}: status 'superseded' and superseded_by must go together")
    return Manifest(as_of=as_of, docs=docs)


def _with_inherited_amendments(d: DocInfo, reproduces: list[str], docs: dict[str, DocInfo]) -> DocInfo:
    """A document that repeats earlier documents' text (a consolidated circular) is changed by every
    amendment to them issued after it; amendments issued before it are already part of its text."""
    have = {a.by for a in d.amended_by}
    added: list[Amendment] = []
    for src in reproduces:
        for a in docs[src].amended_by:
            if a.by in docs and docs[a.by].date > d.date and a.by not in have:
                have.add(a.by)
                added.append(Amendment(a.by, f"{a.scope} (in the text this document repeats from {src})"))
    if not added:
        return d
    return replace(d, amended_by=d.amended_by + tuple(added))
