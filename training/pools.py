"""Readers for the five EDIT and REMOVE augmentation tables."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Optional


def _open_table(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


class LabelSwapper:
    def __init__(self, swap_pool_path: Optional[str] = None, label_pool_path: Optional[str] = None) -> None:
        self.swap_pool_path = swap_pool_path
        self.label_pool_path = label_pool_path
        self.swaps: dict[str, list[str]] = self._read_swap_pool(swap_pool_path)
        self.labels: list[str] = self._read_label_pool(label_pool_path)

    @staticmethod
    def _read_swap_pool(path: Optional[str]) -> dict[str, list[str]]:
        if not path:
            return {}
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"swap_pool not found: {path}")
        out: dict[str, list[str]] = {}
        with _open_table(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row.get("label")
                proposals = row.get("proposals") or []
                if label and proposals:
                    out[label] = list(proposals)
        return out

    @staticmethod
    def _read_label_pool(path: Optional[str]) -> list[str]:
        if not path:
            return []
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"label_pool not found: {path}")
        labels: list[str] = []
        with _open_table(p) as f:
            for line in f:
                if not line or line.startswith("#"):
                    continue
                label = line.split("\t", 1)[0].strip()
                if label:
                    labels.append(label)
        return labels

    def swap(self, label: str, rng: random.Random | None = None) -> str:
        """Return a different label, or the input label if no swap is available.
        The caller should compare ``out == label`` to detect "no-op" and skip
        the perturbation for that object.
        """
        r = rng or random
        proposals = self.swaps.get(label)
        if proposals:
            choices = [p for p in proposals if p != label]
            if choices:
                return r.choice(choices)
        if self.labels:
            for _ in range(5):
                pick = r.choice(self.labels)
                if pick != label:
                    return pick
        return label

    @property
    def has_pool(self) -> bool:
        return bool(self.swaps) or bool(self.labels)

    def __repr__(self) -> str:
        return f"LabelSwapper(swap_pool={self.swap_pool_path!r} ({len(self.swaps)} entries), label_pool={self.label_pool_path!r} ({len(self.labels)} labels))"


class SynonymPool:
    def __init__(self, synonyms_path: Optional[str] = None) -> None:
        self.synonyms_path = synonyms_path
        self.synonyms: dict[str, list[str]] = self._read_synonyms(synonyms_path)

    @staticmethod
    def _read_synonyms(path: Optional[str]) -> dict[str, list[str]]:
        if not path:
            return {}
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"synonyms file not found: {path}")
        out: dict[str, list[str]] = {}
        with _open_table(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row.get("label")
                synonyms = row.get("synonyms") or []
                if label and synonyms:
                    out[label] = list(synonyms)
        return out

    def get_synonym(self, label: str, rng: random.Random | None = None) -> Optional[str]:
        """Return a random synonym for ``label``, or ``None`` if there is none."""
        synonyms = self.synonyms.get(label)
        if not synonyms:
            return None
        choices = [s for s in synonyms if s != label]
        if not choices:
            return None
        return (rng or random).choice(choices)

    @property
    def has_pool(self) -> bool:
        return bool(self.synonyms)

    def __repr__(self) -> str:
        return f"SynonymPool(path={self.synonyms_path!r} ({len(self.synonyms)} entries))"


class DistractorPool:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self.by_label: dict[str, list[str]] = self._read_pool(path)
        self.flat: list[str] = sorted({d for ds in self.by_label.values() for d in ds})

    @staticmethod
    def _read_pool(path: Optional[str]) -> dict[str, list[str]]:
        if not path:
            return {}
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"distractor pool not found: {path}")
        out: dict[str, list[str]] = {}
        with _open_table(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row.get("label")
                distractors = row.get("distractors") or []
                if label and distractors:
                    out[label] = list(distractors)
        return out

    def random(self, rng: random.Random | None = None) -> Optional[str]:
        """Sample uniformly from the flat-aggregated distractor pool."""
        if not self.flat:
            return None
        return (rng or random).choice(self.flat)

    def for_label(self, label: str, rng: random.Random | None = None) -> Optional[str]:
        """Distractor anchored to ``label``; falls back to ``random`` when absent."""
        anchored = self.by_label.get(label)
        if anchored:
            choices = [d for d in anchored if d != label]
            if choices:
                return (rng or random).choice(choices)
        return self.random(rng)

    @property
    def has_pool(self) -> bool:
        return bool(self.flat)

    def __repr__(self) -> str:
        return f"DistractorPool(path={self.path!r} ({len(self.by_label)} anchors, {len(self.flat)} unique distractors))"


class DescBank:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path
        self.by_label: dict[str, list[str]] = self._read_pool(path)

    @staticmethod
    def _read_pool(path: Optional[str]) -> dict[str, list[str]]:
        if not path:
            return {}
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"desc_bank not found: {path}")
        out: dict[str, list[str]] = {}
        with _open_table(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                label = row.get("label")
                descriptions = row.get("descriptions") or []
                if label and descriptions:
                    out[label] = list(descriptions)
        return out

    def count(self, label: str) -> int:
        """How many unique descriptions are stored for ``label``."""
        descs = self.by_label.get(label)
        return len(descs) if descs else 0

    def sample(self, label: str, rng: random.Random | None = None) -> Optional[str]:
        """Uniform random description for ``label``, or ``None`` if absent/empty."""
        descs = self.by_label.get(label)
        if not descs:
            return None
        return (rng or random).choice(descs)

    def sample_excluding(
        self, label: str, exclude: str, rng: random.Random | None = None, max_retries: int = 8
    ) -> Optional[str]:
        descs = self.by_label.get(label)
        if not descs:
            return None
        r = rng or random
        for _ in range(max_retries):
            pick = r.choice(descs)
            if pick != exclude:
                return pick
        for pick in descs:
            if pick != exclude:
                return pick
        return None

    @property
    def has_pool(self) -> bool:
        return bool(self.by_label)

    def __repr__(self) -> str:
        return f"DescBank(path={self.path!r} ({len(self.by_label)} labels, {sum((len(v) for v in self.by_label.values()))} total descriptions))"
