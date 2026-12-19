"""Simple JSON persistence for learning user preferences between runs."""

from __future__ import annotations

import json
from pathlib import Path

from .arxiv_source import canonical_id
from .models import Profile, RatedPaper, StoredRun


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

    def save_run(self, run: StoredRun) -> None:
        items = self.runs()
        items.append(run)
        self._write(self.runs_path, [item.model_dump(mode="json") for item in items])

    def add_feedback(self, paper_id: str, rating: str, reason: str = "") -> RatedPaper:
        pid = paper_id.strip()
        known = {
            rec.paper.key: rec.paper
            for run in self.runs()
            for rec in run.papers
        }
        if pid not in known and (":" not in pid or pid.startswith(("arXiv:", "https://arxiv.org/", "http://arxiv.org/"))):
            pid = canonical_id(pid)
        if pid not in known:
            raise ValueError(f"Paper {pid} is not in your recommendation history")
        paper = known[pid]
        record = RatedPaper(
            source=paper.source, paper_id=paper.paper_id, title=paper.title,
            rating=rating, reason=reason,
        )
        records = self.feedback()
        records.append(record)
        self._write(self.feedback_path, [item.model_dump() for item in records])
        return record
