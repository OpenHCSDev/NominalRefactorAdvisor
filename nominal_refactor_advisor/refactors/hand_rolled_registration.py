"""Migrate hand-rolled `__init_subclass__` registries onto `AutoRegisterMeta` or `DeclaredFamily`.

Covers three provably-exact mechanical shapes:
1. Attribute-keyed dict registry (`Root.<dict>[cls.<key>] = cls`, with optional
   `if '<key>' in cls.__dict__:` guard) -> `metaclass=AutoRegisterMeta`,
   `__registry_key__ = '<key>'`, and rewriting `<dict>` reads to `.__registry__`.
2. Keyword-argument dict registry (`def __init_subclass__(cls, [* ,] <kw>: str [| None = None], **kw)`
   storing `Root.<dict>[<kw>] = cls`) -> `DeclaredFamily(declared_name=None)`,
   rewriting subclass `<kw>=...` keywords to `declared_name=...`, and rewriting
   `<dict>` membership/lookup/iteration reads to `.names()` / `.member_named(...)` / `.members_with(...)`.
3. Concrete-subclass list roster (`Root.<roster>.append(cls)` on an `ABC` with
   abstract method(s)) -> `metaclass=AutoRegisterMeta`, `__registry_key__ = '__name__'`,
   and rewriting read-only iteration of `<roster>` to `.__registry__.values()`.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordValueCodec,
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
from nominal_refactor_advisor.refactor_concepts import HandRolledRegistrationConcept
from nominal_refactor_advisor.refactors.direct_attribute_access import _class_def_for_symbol
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.subclass_lookup_family import (
    _ABC_NAME,
    _DECLARED_FAMILY_NAME,
    _INIT_SUBCLASS_NAME,
    _FileMigrationProof,
    _class_header_offsets,
    _format_class_header,
    _is_docstring_stmt,
    _resolve_declared_family_module,
    _statement_delete_offsets,
)

_AUTOREGISTER_META_NAME = "AutoRegisterMeta"
_AUTOREGISTER_META_MODULE = "metaclass_registry"
_MUTATING_COLLECTION_METHODS = frozenset(
    {
        "append",
        "clear",
        "extend",
        "insert",
        "pop",
        "popitem",
        "remove",
        "reverse",
        "setdefault",
        "sort",
        "update",
    }
)


def _module_imports_symbol(module_node: ast.Module, symbol_name: str) -> bool:
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(names=aliases):
                if any((alias.asname or alias.name) == symbol_name for alias in aliases):
                    return True
    return False


def _is_super_init_subclass_call(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Expr(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Call(func=ast.Name(id="super")),
                    attr=attr_name,
                )
            )
        ) if attr_name == _INIT_SUBCLASS_NAME:
            return True
    return False


def _body_without_docstring_and_super(func: ast.FunctionDef) -> list[ast.stmt] | None:
    body = [
        stmt
        for idx, stmt in enumerate(func.body)
        if not (idx == 0 and _is_docstring_stmt(stmt))
    ]
    if not body or not _is_super_init_subclass_call(body[0]):
        return None
    return body[1:]


def _empty_container_declaration(
    class_node: ast.ClassDef,
    attr_name: str,
    *,
    expect_dict: bool,
) -> ast.stmt | None:
    for stmt in class_node.body:
        match stmt:
            case ast.AnnAssign(target=ast.Name(id=name), value=val) if name == attr_name:
                if expect_dict and isinstance(val, ast.Dict) and not val.keys:
                    return stmt
                if not expect_dict and isinstance(val, ast.List) and not val.elts:
                    return stmt
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if name == attr_name:
                if expect_dict and isinstance(val, ast.Dict) and not val.keys:
                    return stmt
                if not expect_dict and isinstance(val, ast.List) and not val.elts:
                    return stmt
    return None


def _is_duplicate_guard_on(
    stmt: ast.stmt,
    key_var: str,
    root_name: str,
    dict_attr: str,
) -> bool:
    match stmt:
        case ast.If(
            test=ast.Compare(
                left=ast.Name(id=lhs),
                ops=[ast.In()],
                comparators=[
                    ast.Attribute(value=ast.Name(id=owner), attr=attr)
                ],
            ),
            body=[ast.Raise()],
            orelse=[],
        ) if lhs == key_var and owner in (root_name, "cls") and attr == dict_attr:
            return True
    return False


def _class_has_abstract_method(class_node: ast.ClassDef) -> bool:
    for stmt in class_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                match dec:
                    case ast.Name(id="abstractmethod") | ast.Attribute(attr="abstractmethod"):
                        return True
    return False


def _build_parent_map(root: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(root):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _is_mutating_attr_access(node: ast.Attribute, parents: dict[int, ast.AST]) -> bool:
    if isinstance(node.ctx, (ast.Store, ast.Del)):
        return True
    parent = parents.get(id(node))
    match parent:
        case ast.Subscript(value=val, ctx=ast.Store() | ast.Del()) if val is node:
            return True
        case ast.Attribute(value=val, attr=method_name) if (
            val is node and method_name in _MUTATING_COLLECTION_METHODS
        ):
            return True
        case ast.AugAssign(target=tgt) if tgt is node:
            return True
    return False


def _validate_and_finalize_edits(
    raw_edits_by_file: dict[str, list[tuple[int, int, str]]],
    root_name: str,
) -> tuple[tuple[str, tuple[SourceTextSpanReplacement, ...]], ...]:
    final: list[tuple[str, tuple[SourceTextSpanReplacement, ...]]] = []
    for file_path, edits in sorted(raw_edits_by_file.items()):
        edits.sort(key=lambda item: (item[0], item[1]))
        for prev, nxt in itertools.pairwise(edits):
            if prev[1] > nxt[0]:
                raise NeedsInput(
                    f"overlapping edits in {file_path} while migrating `{root_name}`",
                    NeededInput.PROOF,
                )
        final.append(
            (
                file_path,
                tuple(
                    SourceTextSpanReplacement.from_offsets(
                        start_offset=s,
                        end_offset=e,
                        replacement_source=t,
                    )
                    for s, e, t in edits
                ),
            )
        )
    return tuple(final)


@dataclass(frozen=True)
class HandRolledRegistrationProof(_FileMigrationProof):
    """Source-reproved migration of a hand-rolled `__init_subclass__` registry."""

    migrated_root: str
    summary_text: str

    def rationale(self) -> str:
        return self.summary_text


class _HandRolledRegistryStrategy(ABC, metaclass=AutoRegisterMeta):
    """One provable migration strategy for a hand-rolled `__init_subclass__` registry."""

    __registry_key__ = "strategy_name"
    strategy_name: ClassVar[str]

    @classmethod
    @abstractmethod
    def try_prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        root_file_path: str,
        root_module: ast.Module,
        root_source: str,
        root_indexed: CompactIndexedClass,
        root_node: ast.ClassDef,
        init_sub: ast.FunctionDef,
        remaining_body: list[ast.stmt],
    ) -> HandRolledRegistrationProof | None: ...


class _AttrDictToAutoRegisterStrategy(_HandRolledRegistryStrategy):
    """Migrate `Root.<dict>[cls.<key>] = cls` in `__init_subclass__` to `metaclass=AutoRegisterMeta`."""

    strategy_name = "attr_dict_to_autoregister"

    @classmethod
    def _match_attr_store(
        cls,
        remaining_body: list[ast.stmt],
        root_name: str,
    ) -> tuple[str, str] | None:
        if len(remaining_body) != 1:
            return None
        stmt = remaining_body[0]
        match stmt:
            case ast.Assign(
                targets=[
                    ast.Subscript(
                        value=ast.Attribute(value=ast.Name(id=owner), attr=dict_attr),
                        slice=ast.Attribute(value=ast.Name(id="cls"), attr=key_attr),
                    )
                ],
                value=ast.Name(id="cls"),
            ) if owner in (root_name, "cls"):
                return dict_attr, key_attr
            case ast.If(
                test=ast.Compare(
                    left=ast.Constant(value=str() as guarded_key),
                    ops=[ast.In()],
                    comparators=[ast.Attribute(value=ast.Name(id="cls"), attr="__dict__")],
                ),
                body=[
                    ast.Assign(
                        targets=[
                            ast.Subscript(
                                value=ast.Attribute(value=ast.Name(id=owner), attr=dict_attr),
                                slice=ast.Attribute(value=ast.Name(id="cls"), attr=key_attr),
                            )
                        ],
                        value=ast.Name(id="cls"),
                    )
                ],
                orelse=[],
            ) if owner in (root_name, "cls") and guarded_key == key_attr:
                return dict_attr, key_attr
        return None

    @classmethod
    def try_prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        root_file_path: str,
        root_module: ast.Module,
        root_source: str,
        root_indexed: CompactIndexedClass,
        root_node: ast.ClassDef,
        init_sub: ast.FunctionDef,
        remaining_body: list[ast.stmt],
    ) -> HandRolledRegistrationProof | None:
        if init_sub.args.kwonlyargs or len(init_sub.args.args) != 1:
            return None
        matched = cls._match_attr_store(remaining_body, root_node.name)
        if matched is None:
            return None
        dict_attr, key_attr = matched
        decl_stmt = _empty_container_declaration(root_node, dict_attr, expect_dict=True)
        if decl_stmt is None:
            return None
        if importlib.util.find_spec(_AUTOREGISTER_META_MODULE) is None:
            raise NeedsInput(
                f"`{_AUTOREGISTER_META_MODULE}` is not installed for `{root_node.name}`",
                NeededInput.SOURCE_CHANGE,
            )

        raw_edits: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        root_geometry = SourceTextGeometry(root_source)
        hdr_start, hdr_end = _class_header_offsets(root_geometry, root_node)
        bases = [ast.unparse(b) for b in root_node.bases]
        keywords = [ast.unparse(kw) for kw in root_node.keywords]
        keywords.append(f"metaclass={_AUTOREGISTER_META_NAME}")
        raw_edits[root_file_path].append(
            (hdr_start, hdr_end, _format_class_header(root_node, bases, keywords))
        )

        decl_start, decl_end = root_geometry.required_node_offsets(decl_stmt)
        raw_edits[root_file_path].append(
            (decl_start, decl_end, f"__registry_key__ = {key_attr!r}")
        )
        raw_edits[root_file_path].append(
            _statement_delete_offsets(
                root_geometry,
                init_sub,
                root_node.body,
                frozenset({id(init_sub)}),
            )
        )

        init_sub_ids = frozenset(id(n) for n in ast.walk(init_sub))
        root_body_ids = frozenset(id(n) for n in ast.walk(root_node))
        for file_path, mod_node in sorted(snapshot.module_nodes_by_file_path.items()):
            mod_geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            parents = _build_parent_map(mod_node)
            for node in ast.walk(mod_node):
                if id(node) in init_sub_ids:
                    continue
                match node:
                    case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
                        attr == dict_attr
                        and (
                            owner == root_node.name
                            or (owner == "cls" and file_path == root_file_path and id(node) in root_body_ids)
                        )
                    ):
                        if _is_mutating_attr_access(node, parents):
                            raise NeedsInput(
                                f"`{owner}.{dict_attr}` is mutated at {file_path}:{node.lineno}",
                                NeededInput.SOURCE_CHANGE,
                            )
                        s, e = mod_geometry.required_node_offsets(node)
                        raw_edits[file_path].append((s, e, f"{owner}.__registry__"))
                    case ast.Attribute(
                        value=ast.Attribute(attr=owner), attr=attr
                    ) if owner == root_node.name and attr == dict_attr:
                        if _is_mutating_attr_access(node, parents):
                            raise NeedsInput(
                                f"`{ast.unparse(node)}` is mutated at {file_path}:{node.lineno}",
                                NeededInput.SOURCE_CHANGE,
                            )
                        s, e = mod_geometry.required_node_offsets(node)
                        val_seg = mod_geometry.segment_for_node(node.value)
                        if val_seg is None:
                            raise NeedsInput(
                                f"could not locate `{ast.unparse(node)}` at {file_path}:{node.lineno}",
                                NeededInput.PROOF,
                            )
                        raw_edits[file_path].append((s, e, f"{val_seg}.__registry__"))

        import_stmt = (
            ""
            if _module_imports_symbol(root_module, _AUTOREGISTER_META_NAME)
            else f"from {_AUTOREGISTER_META_MODULE} import {_AUTOREGISTER_META_NAME}"
        )
        return HandRolledRegistrationProof(
            root_file_path=root_file_path,
            import_statement=import_stmt,
            replacements_by_file=_validate_and_finalize_edits(raw_edits, root_node.name),
            migrated_root=root_indexed.symbol,
            summary_text=(
                f"Replace `{root_node.name}` hand-rolled `__init_subclass__` dict `{dict_attr}` "
                f"(keyed by `.{key_attr}`) with `metaclass={_AUTOREGISTER_META_NAME}` (`__registry__`)."
            ),
        )


class _KeywordDictToDeclaredFamilyStrategy(_HandRolledRegistryStrategy):
    """Migrate keyword-arg `__init_subclass__(cls, kw: str, **kwargs)` dict registries to `DeclaredFamily`."""

    strategy_name = "keyword_dict_to_declared_family"

    @classmethod
    def _extract_keyword_param(
        cls,
        init_sub: ast.FunctionDef,
    ) -> tuple[str, bool] | None:
        """Return `(kw_param_name, is_optional_none)` when signature accepts one registration keyword."""

        match init_sub.args:
            case ast.arguments(
                posonlyargs=[],
                args=[_, kw_arg],
                kwonlyargs=[],
                defaults=[],
            ):
                return kw_arg.arg, False
            case ast.arguments(
                posonlyargs=[],
                args=[_, kw_arg],
                kwonlyargs=[],
                defaults=[ast.Constant(value=None)],
            ):
                return kw_arg.arg, True
            case ast.arguments(
                posonlyargs=[],
                args=[_],
                kwonlyargs=[kw_arg],
                kw_defaults=[None],
            ):
                return kw_arg.arg, False
            case ast.arguments(
                posonlyargs=[],
                args=[_],
                kwonlyargs=[kw_arg],
                kw_defaults=[ast.Constant(value=None)],
            ):
                return kw_arg.arg, True
        return None

    @classmethod
    def _match_keyword_store(
        cls,
        remaining_body: list[ast.stmt],
        root_name: str,
        kw_name: str,
    ) -> tuple[str, bool] | None:
        """Return `(dict_attr, stores_attr_on_cls)` if `remaining_body` only stores `Root.<dict>[<kw>] = cls`."""

        stores_attr = False
        stmts = list(remaining_body)
        if len(stmts) == 1:
            match stmts[0]:
                case ast.If(
                    test=ast.Compare(
                        left=ast.Name(id=lhs),
                        ops=[ast.IsNot()],
                        comparators=[ast.Constant(value=None)],
                    ),
                    body=inner_body,
                    orelse=[],
                ) if lhs == kw_name:
                    stmts = list(inner_body)

        dict_attr: str | None = None
        for stmt in stmts:
            match stmt:
                case ast.Assign(
                    targets=[ast.Attribute(value=ast.Name(id="cls"), attr=attr)],
                    value=ast.Name(id=rhs),
                ) if attr == kw_name and rhs == kw_name:
                    stores_attr = True
                    continue
                case ast.Assign(
                    targets=[
                        ast.Subscript(
                            value=ast.Attribute(value=ast.Name(id=owner), attr=attr),
                            slice=ast.Name(id=rhs),
                        )
                    ],
                    value=ast.Name(id="cls"),
                ) if owner in (root_name, "cls") and rhs == kw_name:
                    dict_attr = attr
                    continue
            if dict_attr is None:
                # Duplicate guard may precede assignment; check against any attr
                match stmt:
                    case ast.If(
                        test=ast.Compare(
                            left=ast.Name(id=lhs),
                            ops=[ast.In()],
                            comparators=[ast.Attribute(value=ast.Name(id=owner), attr=guarded_attr)],
                        ),
                        body=[ast.Raise()],
                        orelse=[],
                    ) if lhs == kw_name and owner in (root_name, "cls"):
                        dict_attr = guarded_attr
                        continue
            if dict_attr is not None and _is_duplicate_guard_on(stmt, kw_name, root_name, dict_attr):
                continue
            return None
        if dict_attr is None:
            return None
        has_store = any(
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Subscript)
            for stmt in stmts
        )
        return (dict_attr, stores_attr) if has_store else None

    @classmethod
    def try_prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        root_file_path: str,
        root_module: ast.Module,
        root_source: str,
        root_indexed: CompactIndexedClass,
        root_node: ast.ClassDef,
        init_sub: ast.FunctionDef,
        remaining_body: list[ast.stmt],
    ) -> HandRolledRegistrationProof | None:
        kw_info = cls._extract_keyword_param(init_sub)
        if kw_info is None:
            return None
        kw_name, is_optional = kw_info
        matched = cls._match_keyword_store(remaining_body, root_node.name, kw_name)
        if matched is None:
            return None
        dict_attr, stores_attr = matched
        decl_stmt = _empty_container_declaration(root_node, dict_attr, expect_dict=True)
        if decl_stmt is None:
            return None
        import_module = _resolve_declared_family_module(snapshot, root_module)
        if import_module is None:
            raise NeedsInput(
                f"no `{_DECLARED_FAMILY_NAME}` owner found for `{root_node.name}`",
                NeededInput.SOURCE_CHANGE,
            )

        class_index = snapshot.compact_class_index
        descendants = sorted(class_index.descendant_symbols(root_indexed.symbol))
        if not descendants:
            raise NeedsInput(
                f"`{root_node.name}` has no scanned subclasses to migrate",
                NeededInput.SOURCE_CHANGE,
            )

        raw_edits: dict[str, list[tuple[int, int, str]]] = defaultdict(list)

        # 1. Root header + deletions
        root_geometry = SourceTextGeometry(root_source)
        hdr_start, hdr_end = _class_header_offsets(root_geometry, root_node)
        kept_bases = [
            ast.unparse(b)
            for b in root_node.bases
            if ast.unparse(b).rsplit(".", 1)[-1] not in (_ABC_NAME, _DECLARED_FAMILY_NAME)
        ]
        new_bases = [_DECLARED_FAMILY_NAME, *kept_bases]
        root_keywords = [ast.unparse(kw) for kw in root_node.keywords]
        root_keywords.append("declared_name=None")
        raw_edits[root_file_path].append(
            (hdr_start, hdr_end, _format_class_header(root_node, new_bases, root_keywords))
        )

        root_deleted: list[ast.stmt] = [decl_stmt, init_sub]
        if stores_attr:
            for stmt in root_node.body:
                match stmt:
                    case ast.AnnAssign(target=ast.Name(id=name), value=None) if name == kw_name:
                        root_deleted.append(stmt)
        root_deleted_ids = frozenset(id(s) for s in root_deleted)
        for stmt in root_deleted:
            raw_edits[root_file_path].append(
                _statement_delete_offsets(root_geometry, stmt, root_node.body, root_deleted_ids)
            )

        # 2. Subclass headers: rewrite `<kw>=...` -> `declared_name=...` (or add `declared_name=None`)
        seen_names: dict[str, str] = {}
        subclass_names: set[str] = {root_node.name}
        for sub_sym in descendants:
            sub_indexed = class_index.class_for(sub_sym)
            if sub_indexed is None:
                raise NeedsInput(f"subclass `{sub_sym}` missing from index", NeededInput.PROOF)
            sub_node = _class_def_for_symbol(snapshot, sub_indexed)
            if sub_node is None:
                raise NeedsInput(f"AST for `{sub_sym}` unavailable", NeededInput.PROOF)
            subclass_names.add(sub_node.name)
            sub_geometry = SourceTextGeometry(snapshot.sources_by_file_path[sub_indexed.file_path])
            kw_node = next((kw for kw in sub_node.keywords if kw.arg == kw_name), None)
            if kw_node is None:
                if not is_optional:
                    raise NeedsInput(
                        f"subclass `{sub_indexed.qualname}` omits required `{kw_name}` keyword",
                        NeededInput.SOURCE_CHANGE,
                    )
                new_kw_list = [*(ast.unparse(kw) for kw in sub_node.keywords), "declared_name=None"]
            else:
                match kw_node.value:
                    case ast.Constant(value=str() as key_val) if key_val:
                        if key_val in seen_names:
                            raise NeedsInput(
                                f"duplicate registration key {key_val!r} on `{seen_names[key_val]}` and `{sub_indexed.qualname}`",
                                NeededInput.SOURCE_CHANGE,
                            )
                        seen_names[key_val] = sub_indexed.qualname
                    case ast.Constant(value=None) if is_optional:
                        pass
                    case _:
                        raise NeedsInput(
                            f"subclass `{sub_indexed.qualname}` passes non-literal `{kw_name}`",
                            NeededInput.SOURCE_CHANGE,
                        )
                new_kw_list = [
                    f"declared_name={ast.unparse(kw.value)}" if kw is kw_node else ast.unparse(kw)
                    for kw in sub_node.keywords
                ]
            sh_start, sh_end = _class_header_offsets(sub_geometry, sub_node)
            sub_bases = [ast.unparse(b) for b in sub_node.bases]
            raw_edits[sub_indexed.file_path].append(
                (sh_start, sh_end, _format_class_header(sub_node, sub_bases, new_kw_list))
            )

        # 3. Rewrite every consumer reference to `Root.<dict_attr>` and verify unused `.<kw_name>`
        init_sub_ids = frozenset(id(n) for n in ast.walk(init_sub))
        root_body_ids = frozenset(id(n) for n in ast.walk(root_node))
        for file_path, mod_node in sorted(snapshot.module_nodes_by_file_path.items()):
            mod_geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            parents = _build_parent_map(mod_node)
            for node in ast.walk(mod_node):
                if id(node) in init_sub_ids:
                    continue
                if stores_attr:
                    match node:
                        case ast.Attribute(value=ast.Name(id=recv), attr=attr) if (
                            attr == kw_name and recv in subclass_names
                        ):
                            raise NeedsInput(
                                f"`{recv}.{kw_name}` is read at {file_path}:{node.lineno}; "
                                "migrate reads to `.declared_name` in source",
                                NeededInput.SOURCE_CHANGE,
                            )
                match node:
                    case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
                        attr == dict_attr
                        and (
                            owner == root_node.name
                            or (owner == "cls" and file_path == root_file_path and id(node) in root_body_ids)
                        )
                    ):
                        cls._rewrite_dict_consumer(
                            node,
                            owner,
                            file_path,
                            mod_geometry,
                            parents,
                            raw_edits[file_path],
                        )

        import_stmt = (
            f"from {import_module} import {_DECLARED_FAMILY_NAME}"
            if import_module
            else ""
        )
        return HandRolledRegistrationProof(
            root_file_path=root_file_path,
            import_statement=import_stmt,
            replacements_by_file=_validate_and_finalize_edits(raw_edits, root_node.name),
            migrated_root=root_indexed.symbol,
            summary_text=(
                f"Migrate `{root_node.name}` keyword `__init_subclass__` registry (`{kw_name}` -> `{dict_attr}`) "
                f"to `{_DECLARED_FAMILY_NAME}` (`member_named` / `names`)."
            ),
        )

    @classmethod
    def _rewrite_dict_consumer(
        cls,
        attr_node: ast.Attribute,
        owner: str,
        file_path: str,
        geometry: SourceTextGeometry,
        parents: dict[int, ast.AST],
        file_edits: list[tuple[int, int, str]],
    ) -> None:
        if _is_mutating_attr_access(attr_node, parents):
            raise NeedsInput(
                f"`{owner}.{attr_node.attr}` is mutated at {file_path}:{attr_node.lineno}",
                NeededInput.SOURCE_CHANGE,
            )
        parent = parents.get(id(attr_node))
        match parent:
            case ast.Subscript(value=val, slice=key_expr, ctx=ast.Load()) if val is attr_node:
                if cls._inside_key_error_try(parent, parents):
                    raise NeedsInput(
                        f"`{owner}.{attr_node.attr}[...]` at {file_path}:{attr_node.lineno} is inside "
                        "`except KeyError`, while `DeclaredFamily.member_named` raises `UnknownFamilyMember(ValueError)`",
                        NeededInput.SOURCE_CHANGE,
                    )
                s, e = geometry.required_node_offsets(parent)
                key_seg = geometry.segment_for_node(key_expr) or ast.unparse(key_expr)
                file_edits.append((s, e, f"{owner}.member_named({key_seg})"))
                return
            case ast.Compare(
                ops=[ast.In() | ast.NotIn()],
                comparators=[comp],
            ) if comp is attr_node:
                s, e = geometry.required_node_offsets(attr_node)
                file_edits.append((s, e, f"{owner}.names()"))
                return
            case ast.Attribute(value=val, attr="keys") if val is attr_node:
                grandparent = parents.get(id(parent))
                match grandparent:
                    case ast.Call(func=fn, args=[], keywords=[]) if fn is parent:
                        s, e = geometry.required_node_offsets(grandparent)
                        file_edits.append((s, e, f"{owner}.names()"))
                        return
            case ast.Attribute(value=val, attr="values") if val is attr_node:
                grandparent = parents.get(id(parent))
                match grandparent:
                    case ast.Call(func=fn, args=[], keywords=[]) if fn is parent:
                        s, e = geometry.required_node_offsets(grandparent)
                        file_edits.append((s, e, f"{owner}.members_with({owner})"))
                        return
        raise NeedsInput(
            f"unsupported read of `{owner}.{attr_node.attr}` at {file_path}:{attr_node.lineno} "
            "for `DeclaredFamily` migration",
            NeededInput.SOURCE_CHANGE,
        )

    @staticmethod
    def _inside_key_error_try(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
        curr: ast.AST | None = node
        while curr is not None:
            if isinstance(curr, ast.Try):
                for handler in curr.handlers:
                    if isinstance(handler.type, ast.Name) and handler.type.id == "KeyError":
                        return True
            curr = parents.get(id(curr))
        return False


class _ListRosterToAutoRegisterStrategy(_HandRolledRegistryStrategy):
    """Migrate `Root.<roster>.append(cls)` on an abstract root class to `metaclass=AutoRegisterMeta`."""

    strategy_name = "list_roster_to_autoregister"

    @classmethod
    def _match_list_append(
        cls,
        remaining_body: list[ast.stmt],
        root_name: str,
    ) -> str | None:
        if len(remaining_body) != 1:
            return None
        match remaining_body[0]:
            case ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id=owner), attr=roster_attr),
                        attr="append",
                    ),
                    args=[ast.Name(id="cls")],
                    keywords=[],
                )
            ) if owner in (root_name, "cls"):
                return roster_attr
        return None

    @classmethod
    def try_prove(
        cls,
        snapshot: CodemodSourceSnapshot,
        root_file_path: str,
        root_module: ast.Module,
        root_source: str,
        root_indexed: CompactIndexedClass,
        root_node: ast.ClassDef,
        init_sub: ast.FunctionDef,
        remaining_body: list[ast.stmt],
    ) -> HandRolledRegistrationProof | None:
        if init_sub.args.kwonlyargs or len(init_sub.args.args) != 1:
            return None
        roster_attr = cls._match_list_append(remaining_body, root_node.name)
        if roster_attr is None:
            return None
        if not _class_has_abstract_method(root_node):
            raise NeedsInput(
                f"`{root_node.name}` has no `@abstractmethod`; `AutoRegisterMeta` with `__name__` "
                "would also register the root class itself",
                NeededInput.SOURCE_CHANGE,
            )
        decl_stmt = _empty_container_declaration(root_node, roster_attr, expect_dict=False)
        if decl_stmt is None:
            return None
        if importlib.util.find_spec(_AUTOREGISTER_META_MODULE) is None:
            raise NeedsInput(
                f"`{_AUTOREGISTER_META_MODULE}` is not installed for `{root_node.name}`",
                NeededInput.SOURCE_CHANGE,
            )

        descendants = sorted(snapshot.compact_class_index.descendant_symbols(root_indexed.symbol))
        simple_names = [
            indexed.simple_name
            for sym in descendants
            if (indexed := snapshot.compact_class_index.class_for(sym)) is not None
        ]
        if len(simple_names) != len(set(simple_names)):
            raise NeedsInput(
                f"`{root_node.name}` has colliding subclass names; cannot key `AutoRegisterMeta` by `__name__`",
                NeededInput.SOURCE_CHANGE,
            )

        raw_edits: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
        root_geometry = SourceTextGeometry(root_source)
        hdr_start, hdr_end = _class_header_offsets(root_geometry, root_node)
        bases = [ast.unparse(b) for b in root_node.bases]
        keywords = [ast.unparse(kw) for kw in root_node.keywords]
        keywords.append(f"metaclass={_AUTOREGISTER_META_NAME}")
        raw_edits[root_file_path].append(
            (hdr_start, hdr_end, _format_class_header(root_node, bases, keywords))
        )
        decl_start, decl_end = root_geometry.required_node_offsets(decl_stmt)
        raw_edits[root_file_path].append(
            (decl_start, decl_end, "__registry_key__ = '__name__'")
        )
        raw_edits[root_file_path].append(
            _statement_delete_offsets(
                root_geometry,
                init_sub,
                root_node.body,
                frozenset({id(init_sub)}),
            )
        )

        init_sub_ids = frozenset(id(n) for n in ast.walk(init_sub))
        root_body_ids = frozenset(id(n) for n in ast.walk(root_node))
        for file_path, mod_node in sorted(snapshot.module_nodes_by_file_path.items()):
            mod_geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            parents = _build_parent_map(mod_node)
            for node in ast.walk(mod_node):
                if id(node) in init_sub_ids:
                    continue
                match node:
                    case ast.Attribute(value=ast.Name(id=owner), attr=attr) if (
                        attr == roster_attr
                        and (
                            owner == root_node.name
                            or (owner == "cls" and file_path == root_file_path and id(node) in root_body_ids)
                        )
                    ):
                        if _is_mutating_attr_access(node, parents):
                            raise NeedsInput(
                                f"`{owner}.{roster_attr}` is mutated at {file_path}:{node.lineno}",
                                NeededInput.SOURCE_CHANGE,
                            )
                        parent = parents.get(id(node))
                        match parent:
                            case ast.For(iter=it) | ast.comprehension(iter=it) if it is node:
                                s, e = mod_geometry.required_node_offsets(node)
                                raw_edits[file_path].append((s, e, f"{owner}.__registry__.values()"))
                            case _:
                                raise NeedsInput(
                                    f"`{owner}.{roster_attr}` at {file_path}:{node.lineno} is not a simple iteration; "
                                    "migrate consumer to `__registry__.values()` in source",
                                    NeededInput.SOURCE_CHANGE,
                                )

        import_stmt = (
            ""
            if _module_imports_symbol(root_module, _AUTOREGISTER_META_NAME)
            else f"from {_AUTOREGISTER_META_MODULE} import {_AUTOREGISTER_META_NAME}"
        )
        return HandRolledRegistrationProof(
            root_file_path=root_file_path,
            import_statement=import_stmt,
            replacements_by_file=_validate_and_finalize_edits(raw_edits, root_node.name),
            migrated_root=root_indexed.symbol,
            summary_text=(
                f"Replace `{root_node.name}` hand-rolled `__init_subclass__` list roster `{roster_attr}` "
                f"with `metaclass={_AUTOREGISTER_META_NAME}` (`__registry__.values()`)."
            ),
        )


def _prove_hand_rolled_registration(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
) -> HandRolledRegistrationProof:
    _target_id, digest, raw_node = snapshot.target_node_for_rewrite_target(target)
    root_file_path = digest.file_path
    root_module = snapshot.module_nodes_by_file_path.get(root_file_path)
    root_source = snapshot.sources_by_file_path.get(root_file_path)
    if root_module is None or root_source is None:
        raise NeedsInput(f"source for {root_file_path} is unavailable", NeededInput.PROOF)
    target_node: ast.ClassDef | None = raw_node if isinstance(raw_node, ast.ClassDef) else None
    if target_node is None:
        for node in ast.walk(root_module):
            if isinstance(node, ast.ClassDef) and any(item is raw_node for item in node.body):
                target_node = node
                break
    if target_node is None:
        raise NeedsInput(
            f"hand-rolled registration target must be a class or class method, got {type(raw_node).__name__}",
            NeededInput.PROOF,
        )
    if any(kw.arg == "metaclass" for kw in target_node.keywords):
        raise NeedsInput(
            f"`{target_node.name}` already declares a custom metaclass; migrate registration in source",
            NeededInput.SOURCE_CHANGE,
        )
    root_indexed = next(
        (
            indexed
            for indexed in snapshot.compact_class_index.classes_by_symbol.values()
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
    init_sub = next(
        (
            stmt
            for stmt in target_node.body
            if isinstance(stmt, ast.FunctionDef) and stmt.name == _INIT_SUBCLASS_NAME
        ),
        None,
    )
    if init_sub is None:
        raise NeedsInput(
            f"`{target_node.name}` does not define `__init_subclass__`; replace custom metaclass registry in source",
            NeededInput.SOURCE_CHANGE,
        )
    remaining_body = _body_without_docstring_and_super(init_sub)
    if not remaining_body:
        raise NeedsInput(
            f"`{target_node.name}.__init_subclass__` does not follow a simple `super()` + registration shape",
            NeededInput.SOURCE_CHANGE,
        )
    for strategy in _HandRolledRegistryStrategy.__registry__.values():
        proof = strategy.try_prove(
            snapshot,
            root_file_path,
            root_module,
            root_source,
            root_indexed,
            target_node,
            init_sub,
            remaining_body,
        )
        if proof is not None:
            return proof
    raise NeedsInput(
        f"`{target_node.name}.__init_subclass__` has custom registration side effects; "
        "replace with `AutoRegisterMeta` or `DeclaredFamily` in source",
        NeededInput.SOURCE_CHANGE,
    )


@dataclass(frozen=True, kw_only=True)
class MigrateHandRolledRegistrationOperation(RepositorySourceReprovedOperation):
    """Migrate a hand-rolled `__init_subclass__` registry class onto `AutoRegisterMeta` or `DeclaredFamily`."""

    operation_key_value: ClassVar[str] = "migrate_hand_rolled_registration"
    target: SourceRewriteTarget = codemod_payload_field(
        PayloadRecordValueCodec(SourceRewriteTarget)
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        proof = _prove_hand_rolled_registration(snapshot, self.target)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))


class HandRolledRegistrationFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    HandRolledRegistrationConcept,
):
    """Synthesize `AutoRegisterMeta`/`DeclaredFamily` codemods for hand-rolled `__init_subclass__` registries."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "hand-rolled registration migration needs source context and class evidence",
                (NeededInput.PROOF,),
            )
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
            proof = _prove_hand_rolled_registration(snapshot, target)
            operation = MigrateHandRolledRegistrationOperation(target=target)
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=proof.rationale(),
            ).with_proved_operation(operation, snapshot)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "HandRolledRegistrationFindingRecipeSynthesizer",
    "HandRolledRegistrationProof",
    "MigrateHandRolledRegistrationOperation",
)
