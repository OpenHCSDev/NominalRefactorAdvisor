from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from dataclasses import dataclass
from collections.abc import Iterable

AssignmentTargetNameProjection = declare_record('AssignmentTargetNameProjection', [('target', 'ast.expr')], namespace={'sequence_targets': property(lambda self: tuple(self.target.elts) if isinstance(self.target, ast.Tuple | ast.List) else None), 'pair_first_target': property(lambda self: None if (targets := self.sequence_targets) is None or len(targets) != 2 else AssignmentTargetNameProjection(targets[0]).named_target), 'leaf_targets': property(lambda self: AssignmentTargetNameProjection(self.target.value).leaf_targets if isinstance(self.target, ast.Starred) else tuple((target for item in items for target in AssignmentTargetNameProjection(item).leaf_targets)) if (items := self.sequence_targets) is not None else (self.target,)), 'names': property(lambda self: tuple((target.id for target in self.leaf_targets if isinstance(target, ast.Name)))), 'binds_only_names': property(lambda self: all((isinstance(target, ast.Name) for target in self.leaf_targets))), 'named_target': property(lambda self: self.target if isinstance(self.target, ast.Name) else None), 'direct_name': property(lambda self: None if (target := self.named_target) is None else target.id)})
AssignmentStatementNameProjection = declare_record('AssignmentStatementNameProjection', [('statement', 'ast.stmt')], namespace={'targets': property(lambda self: tuple(self.statement.targets) if isinstance(self.statement, ast.Assign) else (self.statement.target,) if isinstance(self.statement, (ast.AnnAssign, ast.AugAssign)) else ()), 'names': property(lambda self: tuple((name for target in self.targets for name in AssignmentTargetNameProjection(target).names))), 'direct_name': property(lambda self: AssignmentTargetNameProjection(targets[0]).direct_name if len((targets := self.targets)) == 1 else None), 'binds_only_names': property(lambda self: bool(self.targets) and all((AssignmentTargetNameProjection(target).binds_only_names for target in self.targets)))})

@dataclass(frozen=True)
class NamedAssignmentSelection:
    names: tuple[str, ...]
    def statements(self, body: Iterable[ast.stmt]) -> tuple[ast.stmt, ...]:
        requested = frozenset(self.names)
        selected = []
        occurrences = {name: 0 for name in requested}
        for statement in body:
            if not (matched := (requested & (names := frozenset((projection := AssignmentStatementNameProjection(statement)).names)))): continue
            if names - requested: raise ValueError(f'Selected assignment statement also declares unselected names {tuple(sorted(names - requested))!r}')
            if not projection.binds_only_names: raise ValueError('Selected assignment also writes a non-name target')
            for name in matched: occurrences[name] += 1
            selected.append(statement)
        missing = tuple(sorted((name for name, count in occurrences.items() if count == 0)))
        repeated = tuple(sorted((name for name, count in occurrences.items() if count > 1)))
        if missing: raise ValueError(f'No assignment statements found for {missing!r}')
        if repeated: raise ValueError(f'Assignment selection is ambiguous for {repeated!r}')
        return tuple(selected)

@dataclass(frozen=True)
class SingleAssignmentAndValueNameProjection(AssignmentStatementNameProjection):
    @property
    def pair(self) -> tuple[str, ast.expr] | None: return (name, self.statement.value) if isinstance(self.statement, ast.Assign | ast.AnnAssign) and self.statement.value is not None and ((name := self.direct_name) is not None) else None
    @classmethod
    def direct_name_for(cls, statement: ast.stmt) -> str | None: return cls(statement).name
    @property
    def name(self) -> str | None: return None if (pair := self.pair) is None else pair[0]
    @property
    def required_name(self) -> str:
        if (name := self.name) is None: raise ValueError('Statement is not a single direct-name assignment')
        return name
    @property
    def value(self) -> ast.expr | None: return None if (pair := self.pair) is None else pair[1]
