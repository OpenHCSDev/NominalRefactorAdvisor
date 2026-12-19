"""What a refactor still needs before NRA can apply it, and who supplies it.

A check that stops a change is asking for something. Naming which kind of
input it asks for, on every synthesis record, lets one scan list everything
the remaining findings need and lets each kind be supplied in one pass, the
way owner picks already are.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from enum import StrEnum
from typing import Self


class NeededInput(StrEnum):
    """One kind of missing input, who supplies it, and the exact next move."""

    supplied_by: str
    bucket: str
    action: str
    covers_sibling_pick: bool

    OWNER_PICK = (
        "owner_pick",
        "agent/picker via --codemod-owner-picks",
        "owner_picks",
        (
            "Run --emit-owner-picks-template picks.json, fill the class/method "
            "names and one-line docstrings, and re-run with "
            "--codemod-owner-picks picks.json --codemod-apply."
        ),
        True,
    )
    WRITE_SCOPE = (
        "write_scope",
        "caller: permitted write paths",
        "write_scope",
        (
            "Choose an operation whose complete write set stays inside the declared "
            "writable paths, or explicitly change those boundaries. Protected paths "
            "remain readable for proofs; --mutate-siblings never overrides them."
        ),
    )
    SOURCE_CHANGE = (
        "source_change",
        "target repository source overhaul",
        "source_overhaul",
        (
            "Fix the owning family, ABC, or boundary directly in the target "
            "repository in one coherent overhaul: trace callers rather than "
            "treating internal constructor signatures or call sites as fixed "
            "contracts, migrate or delete internal calls in the same change, "
            "and delete every restated branch, compat shim, and silent "
            "fallback; never defer or salami-slice."
        ),
    )
    PROOF = (
        "proof",
        "NRA: missing or overly narrow proof",
        "nra_backlog",
        (
            "Batch the largest high-impact clusters (check top_clusters for direct + "
            "covered blast radius) when widening NRA proofs so one overhaul removes "
            "major finding clusters in one apply; never salami-slice tiny waves."
        ),
    )
    OPERATION = (
        "operation",
        "NRA: missing codemod operation",
        "nra_backlog",
        (
            "Implement the missing codemod operations for the highest-impact "
            "clusters first (check top_clusters for direct + covered blast radius), "
            "then apply across the repository in one batch; never salami-slice tiny waves."
        ),
    )
    UNTYPED = (
        "untyped",
        "NRA: untyped ValueError refusal",
        "nra_backlog",
        (
            "Replace the bare ValueError in NRA with NeedsInput(..., "
            "NeededInput.<KIND>) so the refusal names who moves next."
        ),
    )

    def __new__(
        cls,
        value: str,
        supplied_by: str,
        bucket: str,
        action: str,
        covers_sibling_pick: bool = False,
    ) -> Self:
        member = str.__new__(cls, value)
        member._value_ = value
        member.supplied_by = supplied_by
        member.bucket = bucket
        member.action = action
        member.covers_sibling_pick = covers_sibling_pick
        return member

    @classmethod
    def distinct(cls, needs: Iterable[NeededInput]) -> tuple[NeededInput, ...]:
        """Each kind once, in declaration order; nothing typed reads as untyped."""

        present = frozenset(needs)
        return tuple(member for member in cls if member in present) or (cls.UNTYPED,)

    @classmethod
    def priority_rank(cls, needs: Iterable[NeededInput]) -> int:
        """Return declaration-order rank of the most actionable needed input."""

        members = tuple(cls)
        ranks = [members.index(need) for need in needs]
        return min(ranks) if ranks else len(members)


class NeedsInput(ValueError):
    """A check that stops a change, naming the kinds of input it needs."""

    def __init__(self, message: str, *needs: NeededInput) -> None:
        super().__init__(message)
        self.needs = NeededInput.distinct(needs)

    def __reduce__(self) -> tuple[type[NeedsInput], tuple[object, ...]]:
        return (type(self), (self.args[0], *self.needs))

    @classmethod
    def every(cls, *checks: Callable[[], object]) -> None:
        """Run each independent check and refuse once, naming every check that
        refused: one scan then shows all a step still needs, not its first."""

        refused: list[ValueError] = []
        for check in checks:
            try:
                check()
            except ValueError as error:
                refused.append(error)
        cls.refuse_all(refused)

    @classmethod
    def refuse_all(cls, refused: Sequence[ValueError]) -> None:
        """Refuse once, naming every refusal in `refused`; nothing when it is empty."""

        if len(refused) == 1:
            raise refused[0]
        if refused:
            raise cls(
                "; ".join(str(error) for error in refused),
                *(need for error in refused for need in cls.needs_of(error)),
            )

    @staticmethod
    def needs_of(error: BaseException) -> tuple[NeededInput, ...]:
        """The kinds every `NeedsInput` along `error`'s cause chain names.

        The chain is foreign until decoded: any exception can sit in it, so this
        is the one place that asks which ones name a need.
        """

        found: list[NeededInput] = []
        visited: set[int] = set()
        current: BaseException | None = error
        while current is not None and id(current) not in visited:
            visited.add(id(current))
            if isinstance(current, NeedsInput):
                found.extend(current.needs)
            current = current.__cause__ or current.__context__
        return NeededInput.distinct(found)
