"""What is wrong with a part spec, said so that a model or a person can fix it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecIssue:
    """One problem, located: ``path`` is e.g. ``parameters.leg`` or ``features[3].radius``."""

    path: str
    message: str
    hint: str | None = None

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" + (f" ({self.hint})" if self.hint else "")


class SpecError(ValueError):
    """Every problem found in a spec, reported together so they can be fixed in one go."""

    def __init__(self, issues: list[SpecIssue]) -> None:
        self.issues = issues
        super().__init__("; ".join(str(issue) for issue in issues))

    @classmethod
    def single(cls, path: str, message: str, hint: str | None = None) -> SpecError:
        return cls([SpecIssue(path, message, hint)])

    def as_list(self) -> list[str]:
        """The issues as plain strings, for a tool result."""
        return [str(issue) for issue in self.issues]
