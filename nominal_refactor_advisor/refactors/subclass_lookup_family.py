"""Migrate a `__subclasses__()` key-scanning class family onto `DeclaredFamily`.

When a class family scans `cls.__subclasses__()` in a `@classmethod` comparing a
string class attribute against a lookup parameter and raising on miss (MEMB-1 / MEMB-4),
this codemod makes the root inherit `DeclaredFamily`, deletes the manual key attribute
and lookup method, adds minimal `affix` / `declared_name` keywords on the headers, and
rewrites callers (`Root.by_key(x)` -> `Root.member_named(x)` and
`[c.key for c in Root.__subclasses__()]` -> `list(Root.names())`).
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import (
    RepositorySourceReprovedOperation,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import SubclassLookupFamilyConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import _class_def_for_symbol
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)

_DECLARED_FAMILY_NAME = "DeclaredFamily"
_DEFAULT_DECLARED_FAMILY_MODULE = "agent_comms.nominal.declared_family"
_ABC_NAME = "ABC"
_INIT_SUBCLASS_NAME = "__init_subclass__"
_SUBCLASSES_METHOD = "__subclasses__"
_RAISING_MISS_EXCEPTIONS = frozenset({"KeyError", "ValueError"})
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SUMMARY_SYMBOL_RE = re.compile(r"^`([^`]+)` scans `cls\.__subclasses__\(\)` comparing `\.([A-Za-z_][A-Za-z0-9_]*)`")


def _camel_to_snake(name: str) -> str:
    return _CAMEL_BOUNDARY_RE.sub("_", name).lower()


def _derived_declared_name(class_name: str, affix: str | None) -> str:
    stem = class_name
    if affix and stem.endswith(affix) and len(stem) > len(affix):
        stem = stem[: -len(affix)]
    return _camel_to_snake(stem)


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _statement_delete_offsets(
    geometry: SourceTextGeometry,
    stmt: ast.stmt,
    containing_body: Sequence[ast.stmt],
    deleted_ids: frozenset[int],
) -> tuple[int, int, str]:
    start, end = geometry.required_node_offsets(stmt)
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.decorator_list:
        first_dec = geometry.node_offsets(stmt.decorator_list[0])
        if first_dec is not None:
            at_pos = geometry.source.rfind("@", 0, first_dec[0] + 1)
            if at_pos != -1:
                start = min(start, at_pos)
    remaining = [
        item
        for idx, item in enumerate(containing_body)
        if id(item) not in deleted_ids and not (idx == 0 and _is_docstring_stmt(item))
    ]
    line_start = geometry.source.rfind("\n", 0, start) + 1
    if not remaining:
        return (start, end, "pass")
    line_end = geometry.source.find("\n", end)
    delete_end = line_end + 1 if line_end != -1 else end
    return (line_start, delete_end, "")


def _class_header_offsets(
    geometry: SourceTextGeometry,
    class_node: ast.ClassDef,
) -> tuple[int, int]:
    """Return `(start, colon_end)` covering `class Name(...):` up to and including `:`."""

    start, _ = geometry.required_node_offsets(class_node)
    if class_node.body:
        body_start, _ = geometry.required_node_offsets(class_node.body[0])
    else:
        body_start = len(geometry.source)
    colon_pos = geometry.source.rfind(":", start, body_start)
    if colon_pos == -1:
        raise NeedsInput(
            f"could not locate header colon for class `{class_node.name}`",
            NeededInput.PROOF,
        )
    return start, colon_pos + 1


def _format_class_header(
    class_node: ast.ClassDef,
    bases: Sequence[str],
    keywords: Sequence[str],
) -> str:
    args = [*bases, *keywords]
    if args:
        return f"class {class_node.name}({', '.join(args)}):"
    return f"class {class_node.name}:"


def _module_imports_declared_family(module_node: ast.Module) -> bool:
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(names=aliases):
                for alias in aliases:
                    if (alias.asname or alias.name) == _DECLARED_FAMILY_NAME:
                        return True
    return False


def _resolve_declared_family_module(
    snapshot: CodemodSourceSnapshot,
    target_module: ast.Module,
) -> str | None:
    if _module_imports_declared_family(target_module):
        return ""
    for indexed in snapshot.compact_class_index.classes_by_symbol.values():
        if indexed.simple_name == _DECLARED_FAMILY_NAME:
            return indexed.module_name
    for module_node in snapshot.module_nodes_by_file_path.values():
        for stmt in module_node.body:
            match stmt:
                case ast.ImportFrom(module=str() as mod_name, names=aliases):
                    for alias in aliases:
                        match alias:
                            case ast.alias(name=alias_name, asname=None) if (
                                alias_name == _DECLARED_FAMILY_NAME
                            ):
                                return mod_name
    if importlib.util.find_spec(_DEFAULT_DECLARED_FAMILY_MODULE) is not None:
        return _DEFAULT_DECLARED_FAMILY_MODULE
    return None


def _has_exact_two_positional_args(args: ast.arguments) -> bool:
    match args:
        case ast.arguments(
            posonlyargs=[],
            args=[_, _],
            vararg=None,
            kwonlyargs=[],
            kwarg=None,
        ):
            return True
    return False


def _extract_raising_lookup_shape(
    func: ast.FunctionDef,
    key_attr: str,
) -> tuple[str, str]:
    """Verify `func` is a pure `@classmethod` scanning `cls.__subclasses__()` and raising on miss.

    Returns `(param_name, raised_exception_name)`.
    """

    has_cm = any(
        isinstance(dec, ast.Name) and dec.id == "classmethod"
        for dec in func.decorator_list
    )
    if not has_cm or not _has_exact_two_positional_args(func.args):
        raise NeedsInput(
            f"lookup `{func.name}` has unsupported signature for `DeclaredFamily.member_named`",
            NeededInput.SOURCE_CHANGE,
        )
    param_name = func.args.args[1].arg
    body = [
        stmt
        for idx, stmt in enumerate(func.body)
        if not (idx == 0 and _is_docstring_stmt(stmt))
    ]
    if len(body) != 2:
        raise NeedsInput(
            f"lookup `{func.name}` has extra statements beyond the `__subclasses__()` loop and miss raise",
            NeededInput.SOURCE_CHANGE,
        )
    loop_stmt, miss_stmt = body
    match loop_stmt:
        case ast.For(
            target=ast.Name(id=loop_var),
            iter=ast.Call(
                func=ast.Attribute(value=ast.Name(id="cls"), attr=sub_attr),
                args=[],
                keywords=[],
            ),
            body=[
                ast.If(
                    test=ast.Compare(left=left_expr, ops=[ast.Eq() | ast.Is()], comparators=[right_expr]),
                    body=[ast.Return(value=ast.Name(id=ret_var))],
                    orelse=[],
                )
            ],
            orelse=[],
        ) if sub_attr == _SUBCLASSES_METHOD and ret_var == loop_var:
            matched_compare = False
            match (left_expr, right_expr):
                case (
                    ast.Attribute(value=ast.Name(id=lv), attr=attr),
                    ast.Name(id=rv),
                ) if lv == loop_var and attr == key_attr and rv == param_name:
                    matched_compare = True
                case (
                    ast.Name(id=lv),
                    ast.Attribute(value=ast.Name(id=rv), attr=attr),
                ) if lv == param_name and rv == loop_var and attr == key_attr:
                    matched_compare = True
            if not matched_compare:
                raise NeedsInput(
                    f"lookup `{func.name}` loop does not directly compare `{loop_var}.{key_attr} == {param_name}`",
                    NeededInput.SOURCE_CHANGE,
                )
        case _:
            raise NeedsInput(
                f"lookup `{func.name}` body is not a simple `cls.__subclasses__()` key scan",
                NeededInput.SOURCE_CHANGE,
            )
    match miss_stmt:
        case ast.Raise(
            exc=ast.Call(func=ast.Name(id=exc_name)) | ast.Name(id=exc_name)
        ) if exc_name in _RAISING_MISS_EXCEPTIONS:
            return param_name, exc_name
        case _:
            raise NeedsInput(
                f"lookup `{func.name}` does not raise KeyError/ValueError on miss "
                "(e.g. returns a default fallback member); migrate to `DeclaredFamily.member_or_default` in source",
                NeededInput.SOURCE_CHANGE,
            )


def _extract_subclass_string_key(
    class_node: ast.ClassDef,
    key_attr: str,
) -> tuple[str, ast.stmt] | None:
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(
                targets=[ast.Name(id=target_id)],
                value=ast.Constant(value=str() as key_val),
            ) if target_id == key_attr and key_val:
                return key_val, stmt
            case ast.AnnAssign(
                target=ast.Name(id=target_id),
                value=ast.Constant(value=str() as key_val),
            ) if target_id == key_attr and key_val:
                return key_val, stmt
    return None


def _choose_affix(subclass_keys: Sequence[tuple[str, str]]) -> str | None:
    """Pick a common CamelCase suffix if it auto-derives at least 2 subclass keys."""

    suffix_counts: dict[str, int] = defaultdict(int)
    for class_name, key_val in subclass_keys:
        parts = _CAMEL_BOUNDARY_RE.split(class_name)
        if len(parts) >= 2:
            suffix = parts[-1]
            if _derived_declared_name(class_name, suffix) == key_val:
                suffix_counts[suffix] += 1
    best_affix: str | None = None
    best_hits = 1
    for suffix, hits in sorted(suffix_counts.items()):
        if hits > best_hits:
            best_hits = hits
            best_affix = suffix
    return best_affix


def _subclasses_key_comprehension_replacement(
    node: ast.AST,
    root_name: str,
    key_attr: str,
) -> str | None:
    """Match `[c.<key> for c in Root.__subclasses__()]` (or set/tuple/gencomp) -> `list(Root.names())`."""

    match node:
        case (
            ast.ListComp(
                elt=ast.Attribute(value=ast.Name(id=var_a), attr=attr),
                generators=[
                    ast.comprehension(
                        target=ast.Name(id=var_b),
                        iter=ast.Call(
                            func=ast.Attribute(value=ast.Name(id=cls_id), attr=sub_attr),
                            args=[],
                            keywords=[],
                        ),
                        ifs=[],
                        is_async=0,
                    )
                ],
            )
        ) if var_a == var_b and attr == key_attr and cls_id == root_name and sub_attr == _SUBCLASSES_METHOD:
            return f"list({root_name}.names())"
        case (
            ast.SetComp(
                elt=ast.Attribute(value=ast.Name(id=var_a), attr=attr),
                generators=[
                    ast.comprehension(
                        target=ast.Name(id=var_b),
                        iter=ast.Call(
                            func=ast.Attribute(value=ast.Name(id=cls_id), attr=sub_attr),
                            args=[],
                            keywords=[],
                        ),
                        ifs=[],
                        is_async=0,
                    )
                ],
            )
        ) if var_a == var_b and attr == key_attr and cls_id == root_name and sub_attr == _SUBCLASSES_METHOD:
            return f"set({root_name}.names())"
    return None


@dataclass(frozen=True)
class _FileMigrationProof:
    """Shared import + per-file span-edit carrier for class-family migration codemods."""

    root_file_path: str
    import_statement: str
    replacements_by_file: tuple[tuple[str, tuple[SourceTextSpanReplacement, ...]], ...]

    def edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        result: list[NominalSourceEdit] = []
        if self.import_statement:
            result.append(
                ModuleImportMutation.from_source(
                    file_path=self.root_file_path,
                    import_source=self.import_statement,
                    rationale=rationale,
                )
            )
        for file_path, replacements in self.replacements_by_file:
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            result.append(
                geometry.nominal_edit(
                    file_path=file_path,
                    replacements=replacements,
                    rationale=rationale,
                )
            )
        return tuple(result)


@dataclass(frozen=True)
class SubclassLookupToDeclaredFamilyProof(_FileMigrationProof):
    """Source-reproved migration of a `__subclasses__()` key-scanning family to `DeclaredFamily`."""

    root_symbol: str
    root_name: str
    lookup_method_name: str
    key_attr: str

    @classmethod
    def proved(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        lookup_method_name: str,
        key_attr: str,
    ) -> SubclassLookupToDeclaredFamilyProof:
        _target_id, digest, target_node = snapshot.target_node_for_rewrite_target(target)
        if not isinstance(target_node, ast.ClassDef):
            raise NeedsInput(
                f"target for subclass lookup migration must be a class, got {type(target_node).__name__}",
                NeededInput.PROOF,
            )
        root_file_path = digest.file_path
        root_module = snapshot.module_nodes_by_file_path.get(root_file_path)
        root_source = snapshot.sources_by_file_path.get(root_file_path)
        if root_module is None or root_source is None:
            raise NeedsInput(f"source for {root_file_path} is unavailable", NeededInput.PROOF)

        class_index = snapshot.compact_class_index
        root_indexed = next(
            (
                indexed
                for indexed in class_index.classes_by_symbol.values()
                if indexed.file_path == root_file_path
                and indexed.simple_name == target_node.name
                and abs(indexed.line - target_node.lineno) <= 5
            ),
            None,
        )
        if root_indexed is None:
            raise NeedsInput(
                f"could not resolve `{target_node.name}` in compact class index",
                NeededInput.PROOF,
            )

        if any(kw.arg == "metaclass" for kw in target_node.keywords):
            raise NeedsInput(
                f"`{target_node.name}` already declares a custom metaclass; migrate to `DeclaredFamily` in source",
                NeededInput.SOURCE_CHANGE,
            )
        if any(
            isinstance(stmt, ast.FunctionDef) and stmt.name == _INIT_SUBCLASS_NAME
            for stmt in target_node.body
        ):
            raise NeedsInput(
                f"`{target_node.name}` defines custom `__init_subclass__`; migrate to `DeclaredFamily` in source",
                NeededInput.SOURCE_CHANGE,
            )

        lookup_func = next(
            (
                stmt
                for stmt in target_node.body
                if isinstance(stmt, ast.FunctionDef) and stmt.name == lookup_method_name
            ),
            None,
        )
        if lookup_func is None:
            raise NeedsInput(
                f"lookup method `{target_node.name}.{lookup_method_name}` not found",
                NeededInput.PROOF,
            )
        _param_name, miss_exc = _extract_raising_lookup_shape(lookup_func, key_attr)

        import_module = _resolve_declared_family_module(snapshot, root_module)
        if import_module is None:
            raise NeedsInput(
                "no `DeclaredFamily` base is declared in this repository or installed packages",
                NeededInput.SOURCE_CHANGE,
            )

        descendant_symbols = sorted(class_index.descendant_symbols(root_indexed.symbol))
        if not descendant_symbols:
            raise NeedsInput(
                f"`{target_node.name}` has no scanned subclasses to migrate",
                NeededInput.SOURCE_CHANGE,
            )

        subclass_entries: list[tuple[CompactIndexedClass, ast.ClassDef, str, ast.stmt]] = []
        seen_keys: dict[str, str] = {}
        for sub_symbol in descendant_symbols:
            sub_indexed = class_index.class_for(sub_symbol)
            if sub_indexed is None:
                raise NeedsInput(
                    f"subclass `{sub_symbol}` is unavailable in the class index",
                    NeededInput.PROOF,
                )
            sub_node = _class_def_for_symbol(snapshot, sub_indexed)
            if sub_node is None:
                raise NeedsInput(
                    f"AST for subclass `{sub_symbol}` is unavailable",
                    NeededInput.PROOF,
                )
            extracted = _extract_subclass_string_key(sub_node, key_attr)
            if extracted is None:
                raise NeedsInput(
                    f"subclass `{sub_indexed.qualname}` does not define a literal string `{key_attr}`",
                    NeededInput.SOURCE_CHANGE,
                )
            key_val, key_stmt = extracted
            if key_val in seen_keys:
                raise NeedsInput(
                    f"duplicate `{key_attr}` value {key_val!r} on `{seen_keys[key_val]}` and `{sub_indexed.qualname}`",
                    NeededInput.SOURCE_CHANGE,
                )
            seen_keys[key_val] = sub_indexed.qualname
            subclass_entries.append((sub_indexed, sub_node, key_val, key_stmt))

        affix = _choose_affix([(node.name, key_val) for _, node, key_val, _ in subclass_entries])

        # Collect edits across all files and check safety of every reference.
        raw_edits_by_file: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

        # 1. Root header & deleted root statements
        root_geometry = SourceTextGeometry(root_source)
        root_header_start, root_header_end = _class_header_offsets(root_geometry, target_node)
        kept_root_bases = [
            ast.unparse(base)
            for base in target_node.bases
            if ast.unparse(base).rsplit(".", 1)[-1] not in (_ABC_NAME, _DECLARED_FAMILY_NAME)
        ]
        new_root_bases = [_DECLARED_FAMILY_NAME, *kept_root_bases]
        root_keywords = [ast.unparse(kw) for kw in target_node.keywords]
        if affix is not None:
            root_keywords.append(f"affix={affix!r}")
        root_keywords.append("declared_name=None")
        raw_edits_by_file[root_file_path].append(
            (
                root_header_start,
                root_header_end,
                _format_class_header(target_node, new_root_bases, root_keywords),
            )
        )

        root_key_stmts = [
            stmt
            for stmt in target_node.body
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == key_attr
            )
            or (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == key_attr
            )
        ]
        root_deleted = [*root_key_stmts, lookup_func]
        root_deleted_ids = frozenset(id(stmt) for stmt in root_deleted)
        for stmt in root_deleted:
            raw_edits_by_file[root_file_path].append(
                _statement_delete_offsets(root_geometry, stmt, target_node.body, root_deleted_ids)
            )

        # 2. Subclass headers & deleted key attributes
        for sub_indexed, sub_node, key_val, key_stmt in subclass_entries:
            sub_source = snapshot.sources_by_file_path[sub_indexed.file_path]
            sub_geometry = SourceTextGeometry(sub_source)
            derived = _derived_declared_name(sub_node.name, affix)
            if derived != key_val:
                hdr_start, hdr_end = _class_header_offsets(sub_geometry, sub_node)
                sub_bases = [ast.unparse(base) for base in sub_node.bases]
                sub_keywords = [ast.unparse(kw) for kw in sub_node.keywords]
                sub_keywords.append(f"declared_name={key_val!r}")
                raw_edits_by_file[sub_indexed.file_path].append(
                    (
                        hdr_start,
                        hdr_end,
                        _format_class_header(sub_node, sub_bases, sub_keywords),
                    )
                )
            raw_edits_by_file[sub_indexed.file_path].append(
                _statement_delete_offsets(
                    sub_geometry,
                    key_stmt,
                    sub_node.body,
                    frozenset({id(key_stmt)}),
                )
            )

        # 3. Rewrite callers (`Root.by_key(...)` -> `Root.member_named(...)` and
        #    `[c.key for c in Root.__subclasses__()]` -> `list(Root.names())`)
        #    and verify no unhandled `.key` or `KeyError` catch breaks.
        lookup_node_ids = frozenset(id(node) for node in ast.walk(lookup_func))
        family_names = frozenset({target_node.name, *(sub_node.name for _, sub_node, _, _ in subclass_entries)})

        for file_path, mod_node in sorted(snapshot.module_nodes_by_file_path.items()):
            mod_source = snapshot.sources_by_file_path[file_path]
            mod_geometry = SourceTextGeometry(mod_source)
            comp_consumed_ids: set[int] = set()
            for node in ast.walk(mod_node):
                if id(node) in lookup_node_ids:
                    continue
                comp_repl = _subclasses_key_comprehension_replacement(
                    node, target_node.name, key_attr
                )
                if comp_repl is not None:
                    offsets = mod_geometry.node_offsets(node)
                    if offsets is None:
                        raise NeedsInput(
                            f"could not locate comprehension span in {file_path}",
                            NeededInput.PROOF,
                        )
                    raw_edits_by_file[file_path].append((offsets[0], offsets[1], comp_repl))
                    for inner in ast.walk(node):
                        comp_consumed_ids.add(id(inner))

            for node in ast.walk(mod_node):
                if id(node) in lookup_node_ids or id(node) in comp_consumed_ids:
                    continue
                if isinstance(node, ast.Try) and miss_exc == "KeyError":
                    catches_key_error = any(
                        isinstance(h.type, ast.Name) and h.type.id == "KeyError"
                        for h in node.handlers
                    )
                    if catches_key_error and any(
                        isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == target_node.name
                        and sub.attr == lookup_method_name
                        for stmt in node.body
                        for sub in ast.walk(stmt)
                    ):
                        raise NeedsInput(
                            f"caller in {file_path}:{node.lineno} catches `KeyError` around "
                            f"`{target_node.name}.{lookup_method_name}`, while `DeclaredFamily.member_named` "
                            "raises `UnknownFamilyMember(ValueError)`; update the handler in source",
                            NeededInput.SOURCE_CHANGE,
                        )
                match node:
                    case ast.Attribute(
                        value=ast.Name(id=recv_name),
                        attr=attr_name,
                    ) if recv_name == target_node.name and attr_name == lookup_method_name:
                        offsets = mod_geometry.node_offsets(node)
                        if offsets is None:
                            raise NeedsInput(
                                f"could not locate `{target_node.name}.{lookup_method_name}` at {file_path}:{node.lineno}",
                                NeededInput.PROOF,
                            )
                        raw_edits_by_file[file_path].append(
                            (offsets[0], offsets[1], f"{target_node.name}.member_named")
                        )
                    case ast.Attribute(
                        value=ast.Name(id=recv_name),
                        attr=attr_name,
                    ) if recv_name in family_names and attr_name == key_attr:
                        raise NeedsInput(
                            f"`{recv_name}.{key_attr}` is read at {file_path}:{node.lineno}; "
                            "migrate external key reads to `.declared_name` in source",
                            NeededInput.SOURCE_CHANGE,
                        )

        final_replacements: list[tuple[str, tuple[SourceTextSpanReplacement, ...]]] = []
        for file_path, edits in sorted(raw_edits_by_file.items()):
            edits.sort(key=lambda item: (item[0], item[1]))
            for prev, nxt in itertools.pairwise(edits):
                if prev[1] > nxt[0]:
                    raise NeedsInput(
                        f"overlapping edits in {file_path} while migrating `{target_node.name}`",
                        NeededInput.PROOF,
                    )
            final_replacements.append(
                (
                    file_path,
                    tuple(
                        SourceTextSpanReplacement.from_offsets(
                            start_offset=start,
                            end_offset=end,
                            replacement_source=text,
                        )
                        for start, end, text in edits
                    ),
                )
            )

        import_stmt = (
            f"from {import_module} import {_DECLARED_FAMILY_NAME}"
            if import_module
            else ""
        )
        return cls(
            root_file_path=root_file_path,
            import_statement=import_stmt,
            replacements_by_file=tuple(final_replacements),
            root_symbol=root_indexed.symbol,
            root_name=target_node.name,
            lookup_method_name=lookup_method_name,
            key_attr=key_attr,
        )

    def rationale(self) -> str:
        return (
            f"Migrate `{self.root_name}` from manual `__subclasses__()` scanning on `.{self.key_attr}` "
            f"(`{self.lookup_method_name}`) to `DeclaredFamily` (`member_named` / `names`)."
        )


@dataclass(frozen=True, kw_only=True)
class SubclassLookupToDeclaredFamilyOperation(RepositorySourceReprovedOperation):
    """Migrate a `__subclasses__()` key-scanning root class family to `DeclaredFamily`."""

    operation_key_value: ClassVar[str] = "subclass_lookup_to_declared_family"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )
    lookup_method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    key_attr: str = codemod_payload_field(RequiredStringPayloadValueCodec())

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = SubclassLookupToDeclaredFamilyProof.proved(
            snapshot,
            self.target,
            self.lookup_method_name,
            self.key_attr,
        )
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class SubclassLookupFamilyFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    SubclassLookupFamilyConcept,
):
    """Synthesize `DeclaredFamily` migration codemods for `subclass_lookup_family` findings."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "subclass lookup migration needs source context and class evidence",
                (NeededInput.PROOF,),
            )
        match = _SUMMARY_SYMBOL_RE.match(finding.summary)
        if match is None:
            return self.rejected_evaluation(
                "could not parse lookup symbol and key attribute from finding summary",
                (NeededInput.PROOF,),
            )
        full_symbol, key_attr = match.group(1), match.group(2)
        if "." not in full_symbol:
            return self.rejected_evaluation(
                f"unexpected lookup symbol `{full_symbol}`",
                (NeededInput.PROOF,),
            )
        _root_name, lookup_method_name = full_symbol.rsplit(".", 1)
        class_loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        enclosing = snapshot.source_index.targets_by_file.smallest_enclosing_target(
            class_loc.file_path,
            class_loc.line,
            class_loc.line,
        )
        target = (
            SourceRewriteTarget(target_id=enclosing.target_id)
            if enclosing is not None
            else SourceRewriteTarget(
                file_path=class_loc.file_path,
                target_qualname=class_loc.symbol,
            )
        )
        try:
            proof = SubclassLookupToDeclaredFamilyProof.proved(
                snapshot,
                target,
                lookup_method_name,
                key_attr,
            )
            operation = SubclassLookupToDeclaredFamilyOperation(
                target=target,
                lookup_method_name=lookup_method_name,
                key_attr=key_attr,
            )
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "SubclassLookupFamilyFindingRecipeSynthesizer",
    "SubclassLookupToDeclaredFamilyOperation",
    "SubclassLookupToDeclaredFamilyProof",
)
