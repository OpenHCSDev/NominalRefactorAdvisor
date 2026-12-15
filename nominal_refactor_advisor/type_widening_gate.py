"""Diff-base AST collector detecting type-annotation widening to `object` or `Any`."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.relocation_hints import MemberReaderIndex

_ERASED_TYPE_ATOMS: frozenset[str] = frozenset({
    "Any",
    "object",
    "typing.Any",
    "builtins.object",
})


def is_erased_type_text(text: str) -> bool:
    """Return True when an unparsed annotation is `object`/`Any` (or `Optional`/union of it)."""
    cleaned = text.strip().strip("'\"")
    if cleaned in _ERASED_TYPE_ATOMS:
        return True
    if "|" in cleaned:
        parts = [p.strip() for p in cleaned.split("|")]
        non_none = [p for p in parts if p != "None"]
        return bool(non_none) and all(p in _ERASED_TYPE_ATOMS for p in non_none)
    for prefix in ("Optional[", "typing.Optional["):
        if cleaned.startswith(prefix) and cleaned.endswith("]"):
            inner = cleaned[len(prefix) : -1].strip()
            return inner in _ERASED_TYPE_ATOMS
    return False


@dataclass(frozen=True, slots=True)
class TypeWideningRecord:
    """One concrete type annotation widened to `object` or `Any` vs `--diff-base`."""

    rel_path: str
    line: int
    symbol_key: str
    slot_label: str
    before_type: str
    after_type: str
    relocation_hint: str = ""


class _SimpleNameTargetExtractor(ast.NodeVisitor):
    """Extracts the identifier of an `ast.Name` assignment target via AST dispatch."""

    def __init__(self) -> None:
        self.name: str = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.name = node.id


class _AnnotationMapCollector(ast.NodeVisitor):
    """Collects `(symbol_key, slot_label) -> (unparsed_annotation, lineno)` for a module."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self._class_stack: list[str] = []
        self.slots: dict[tuple[str, str], tuple[str, int]] = {}

    def _prefix(self) -> str:
        if not self._class_stack:
            return self._module_name
        return f"{self._module_name}.{'.'.join(self._class_stack)}"

    def _record_arg_annotation(self, sym: str, prefix: str, arg: ast.arg) -> None:
        ann = arg.annotation
        if ann is None:
            return
        self.slots[(sym, f"param `{prefix}{arg.arg}`")] = (ast.unparse(ann), arg.lineno)

    def _record_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        sym = f"{self._prefix()}.{node.name}"
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            self._record_arg_annotation(sym, "", arg)
        for prefix, extra_arg in (("*", node.args.vararg), ("**", node.args.kwarg)):
            if extra_arg is not None:
                self._record_arg_annotation(sym, prefix, extra_arg)
        ret = node.returns
        if ret is not None:
            self.slots[(sym, "return type")] = (ast.unparse(ret), node.lineno)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        for stmt in node.body:
            self.visit(stmt)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_function(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if not (self._class_stack and node.simple):
            return
        extractor = _SimpleNameTargetExtractor()
        extractor.visit(node.target)
        if not extractor.name:
            return
        sym = f"{self._prefix()}.{extractor.name}"
        self.slots[(sym, "field")] = (ast.unparse(node.annotation), node.lineno)


def _relative_posix_path(file_path: Path, repo_root: Path) -> str:
    resolved_root = repo_root.resolve()
    resolved_path = file_path.resolve()
    try:
        return resolved_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return file_path.as_posix()


def collect_type_widening_records(
    *,
    repo_root: Path,
    head_modules: Sequence[ParsedModule],
    base_modules: Sequence[ParsedModule],
    changed_files: Sequence[str],
) -> tuple[TypeWideningRecord, ...]:
    """Collect concrete type annotations widened to `object` or `Any` in changed files."""

    resolved_root = repo_root.resolve()
    target_paths = frozenset(
        str((resolved_root / rel_path).resolve()) for rel_path in changed_files
    )
    head_changed = {
        m.module_name: m
        for m in head_modules
        if m.resolved_file_path in target_paths
    }
    if not head_changed:
        return ()
    base_by_name = {
        m.module_name: m for m in base_modules if m.module_name in head_changed
    }
    records: list[TypeWideningRecord] = []
    for mod_name, head_mod in sorted(head_changed.items()):
        base_mod = base_by_name.get(mod_name)
        if base_mod is None:
            continue
        base_col = _AnnotationMapCollector(mod_name)
        base_col.visit(base_mod.module)
        head_col = _AnnotationMapCollector(mod_name)
        head_col.visit(head_mod.module)
        rel_path = _relative_posix_path(head_mod.path, repo_root)
        for key, (head_ann, head_line) in sorted(head_col.slots.items()):
            base_entry = base_col.slots.get(key)
            if base_entry is None:
                continue
            base_ann, _base_line = base_entry
            if base_ann == head_ann:
                continue
            if not is_erased_type_text(base_ann) and is_erased_type_text(head_ann):
                sym_key, slot_label = key
                records.append(
                    TypeWideningRecord(
                        rel_path=rel_path,
                        line=head_line,
                        symbol_key=sym_key,
                        slot_label=slot_label,
                        before_type=base_ann,
                        after_type=head_ann,
                    )
                )
    if not records:
        return ()
    reader_index = MemberReaderIndex.from_modules(head_modules)
    enriched: list[TypeWideningRecord] = []
    for rec in records:
        member_name = rec.symbol_key.rpartition(".")[2]
        owner_module = ""
        for mod_name in head_changed:
            if rec.symbol_key.startswith(f"{mod_name}."):
                owner_module = mod_name
                break
        hint = (
            reader_index.relocation_hint_for_members(
                (member_name,),
                owner_module,
                local_fix_label="adding a local Protocol/ABC seam",
            )
            if owner_module
            else ""
        )
        enriched.append(replace(rec, relocation_hint=hint))
    return tuple(enriched)
