"""Nominal AST projections for assignment target semantics."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from collections.abc import Iterable



@dataclass(frozen=True)
class AssignmentTargetNameProjection:
    """Projection of names declared by one assignment target expression."""

    target: ast.expr

    @property
    def sequence_targets(self) -> tuple[ast.expr, ...] | None:
        """The immediate unpack targets, without flattening nested sequences."""
        if isinstance(self.target, ast.Tuple | ast.List):
            return tuple(self.target.elts)
        return None

    @property
    def pair_first_target(self) -> ast.Name | None:
        """A direct first name in a fixed two-element unpack."""
        targets = self.sequence_targets
        if targets is None or len(targets) != 2:
            return None
        return AssignmentTargetNameProjection(targets[0]).named_target

    @property
    def leaf_targets(self) -> tuple[ast.expr, ...]:
        """Flatten unpacking once, retaining non-name writes as explicit leaves."""

        if isinstance(self.target, ast.Starred):
            return AssignmentTargetNameProjection(self.target.value).leaf_targets
        items = self.sequence_targets
        if items is not None:
            return tuple(
                target
                for item in items
                for target in AssignmentTargetNameProjection(item).leaf_targets
            )
        return (self.target,)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(target.id for target in self.leaf_targets if isinstance(target, ast.Name))

    @property
    def binds_only_names(self) -> bool:
        return all(isinstance(target, ast.Name) for target in self.leaf_targets)

    @property
    def named_target(self) -> ast.Name | None:
        if isinstance(self.target, ast.Name):
            return self.target
        return None

    @property
    def direct_name(self) -> str | None:
        target = self.named_target
        return None if target is None else target.id


@dataclass(frozen=True)
class AssignmentStatementNameProjection:
    """Projection of assignment target names from one statement."""

    statement: ast.stmt

    @property
    def targets(self) -> tuple[ast.expr, ...]:
        if isinstance(self.statement, ast.Assign):
            return tuple(self.statement.targets)
        if isinstance(self.statement, (ast.AnnAssign, ast.AugAssign)):
            return (self.statement.target,)
        return ()

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(
            name
            for target in self.targets
            for name in AssignmentTargetNameProjection(target).names
        )

    @property
    def direct_name(self) -> str | None:
        """The sole direct-name target, without flattening unpacking or chains."""
        targets = self.targets
        return (
            AssignmentTargetNameProjection(targets[0]).direct_name
            if len(targets) == 1
            else None
        )

    @property
    def binds_only_names(self) -> bool:
        return bool(self.targets) and all(
            AssignmentTargetNameProjection(target).binds_only_names
            for target in self.targets
        )


@dataclass(frozen=True)
class NamedAssignmentSelection:
    """Select complete, unambiguous direct assignment statements by bound name."""

    names: tuple[str, ...]

    def statements(self, body: Iterable[ast.stmt]) -> tuple[ast.stmt, ...]:
        requested = frozenset(self.names)
        selected = []
        occurrences = {name: 0 for name in requested}
        for statement in body:
            projection = AssignmentStatementNameProjection(statement)
            names = frozenset(projection.names)
            matched = requested & names
            if not matched:
                continue
            if names - requested:
                raise ValueError(
                    f"Selected assignment statement also declares unselected names {tuple(sorted(names - requested))!r}"
                )
            if not projection.binds_only_names:
                raise ValueError("Selected assignment also writes a non-name target")
            for name in matched:
                occurrences[name] += 1
            selected.append(statement)
        missing = tuple(
            sorted(name for name, count in occurrences.items() if count == 0)
        )
        repeated = tuple(
            sorted(name for name, count in occurrences.items() if count > 1)
        )
        if missing:
            raise ValueError(f"No assignment statements found for {missing!r}")
        if repeated:
            raise ValueError(f"Assignment selection is ambiguous for {repeated!r}")
        return tuple(selected)


@dataclass(frozen=True)
class SingleAssignmentAndValueNameProjection(AssignmentStatementNameProjection):
    """Projection of a single direct-name assignment and its value expression."""

    @property
    def pair(self) -> tuple[str, ast.expr] | None:
        # The Optional pair protocol (15 readers) predates #81; its absence
        # stays at the ast boundary, where NRA sees it, until they migrate.
        if (
            isinstance(self.statement, ast.Assign | ast.AnnAssign)
            and self.statement.value is not None
            and (name := self.direct_name) is not None
        ):
            return name, self.statement.value
        return None

    @classmethod
    def direct_name_for(cls, statement: ast.stmt) -> str | None:
        return cls(statement).name

    @property
    def name(self) -> str | None:
        pair = self.pair
        if pair is None:
            return None
        return pair[0]

    @property
    def required_name(self) -> str:
        """Return the direct assignment name or reject an invalid projection."""

        name = self.name
        if name is None:
            raise ValueError("Statement is not a single direct-name assignment")
        return name

    @property
    def value(self) -> ast.expr | None:
        pair = self.pair
        if pair is None:
            return None
        return pair[1]
