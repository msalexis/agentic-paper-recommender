"""Simple JSON persistence for learning user preferences between runs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .arxiv_source import canonical_id
from .models import Paper, Profile, RatedPaper, StoredRun


def _feedback_paper(value: str, known: dict[str, Paper]) -> Paper:
    """Resolve a saved ID or paper link using this profile's history only."""
    if value in known:
        return known[value]

    url = value
    if value.lower().startswith(("10.", "doi:10.")):
        url = "https://doi.org/" + value.lower().removeprefix("doi:")
    parsed = urlsplit(url)
    if parsed.scheme in ("http", "https") and parsed.hostname in ("doi.org", "dx.doi.org"):
        url = "https://doi.org" + unquote(parsed.path).lower().rstrip("/")
    elif ":" not in value or value.startswith(("arXiv:", "https://arxiv.org/", "http://arxiv.org/")):
        pid = canonical_id(value)
        if pid in known:
            return known[pid]
        url = f"https://arxiv.org/abs/{pid}"

    matches = [paper for paper in known.values() if paper.url == url]
    if len(matches) == 1:
        return matches[0]
    if matches:
        keys = ", ".join(paper.key for paper in matches)
        raise ValueError(f"Multiple recommendations match this link. Use one of these IDs: {keys}")
    raise ValueError(f"Paper {value} is not in your recommendation history")


class LocalStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.profile_path = self.data_dir / "profile.json"
        self.feedback_path = self.data_dir / "feedback.json"
        self.runs_path = self.data_dir / "runs.json"
        if not self.profile_path.exists():
            self._write(self.profile_path, Profile().model_dump())

    @staticmethod
    def _read(path: Path, default: object) -> object:
        if not path.exists():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, value: object) -> None:
        """Replace JSON atomically so interrupted writes don't truncate state."""
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)

    def profile(self) -> Profile:
        return Profile.model_validate(self._read(self.profile_path, {}))

    def feedback(self) -> list[RatedPaper]:
        return [RatedPaper.model_validate(obj) for obj in self._read(self.feedback_path, [])]

    def runs(self) -> list[StoredRun]:
        return [StoredRun.model_validate(obj) for obj in self._read(self.runs_path, [])]

    def save_report(self, markdown: str, created_at: datetime) -> Path:
        """Use the run's local timestamp and preserve any existing digest."""
        directory = self.data_dir / "reports"
        directory.mkdir(exist_ok=True)
        stem = f"digest_{created_at:%Y-%m-%d_%H-%M-%S}"
        path = directory / f"{stem}.md"
        number = 1
        while True:
            try:
                with path.open("x", encoding="utf-8") as report:
                    report.write(markdown)
                return path
            except FileExistsError:
                number += 1
                path = directory / f"{stem}_{number}.md"

    def save_run(self, run: StoredRun) -> None:
        items = self.runs()
        items.append(run)
        self._write(self.runs_path, [item.model_dump(mode="json") for item in items])

    def add_feedback(self, paper_id: str, rating: str, reason: str = "") -> RatedPaper:
        known = {
            rec.paper.key: rec.paper
            for run in self.runs()
            for rec in run.papers
        }
        paper = _feedback_paper(paper_id.strip(), known)
        record = RatedPaper(
            source=paper.source, paper_id=paper.paper_id, title=paper.title,
            rating=rating, reason=reason,
        )
        records = self.feedback()
        records.append(record)
        self._write(self.feedback_path, [item.model_dump() for item in records])
        return record
