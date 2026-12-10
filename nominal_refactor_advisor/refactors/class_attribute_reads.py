"""Reads of class attributes (`__bases__`, `__orig_bases__`, `__subclasses__`,
`__dict__`, `vars()`)
across the scanned repository and installed ancestor packages."""

from __future__ import annotations

import ast
import builtins
import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from typing import ClassVar, Self

from nominal_refactor_advisor.foreign_family import (
    AttributeAccess,
    CallExpression,
    ConditionalBlock,
    NameExpression,
    NestedScope,
)
from nominal_refactor_advisor.audit.family import Family

from nominal_refactor_advisor.ast_projection import (
    EXIT_STATEMENT_NODES,
    SCOPE_DECLARATION_NODES,
    LoadContextProbe,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    ParsedModuleSet,
    ParsedModuleSetFact,
)
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.class_mro import NativeMroBase, native_root_type
from nominal_refactor_advisor.class_overlap import ClassReceiverBound
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.source_identity import source_path_is_package_init

class _StdlibBasesReaderRule(Family, ABC, root=True, affix="BasesReaderRule"):
    """Known stdlib function reading `__bases__`/`__orig_bases__` safely under MRO shifts."""

    @classmethod
    def is_unaffected(cls, orders: dict[str, tuple[str, ...]]) -> bool:
        del orders
        return True

    @classmethod
    def check(
        cls, module_name: str, function_name: str, orders: dict[str, tuple[str, ...]]
    ) -> bool:
        try:
            rule = cls.decode(f"{module_name}.{function_name}")
        except LookupError:
            return False
        return rule.is_unaffected(orders)


class _AbcUpdateAbstractmethodsBasesReaderRule(
    _StdlibBasesReaderRule, name="abc.update_abstractmethods"
):
    pass


class _DataclassesAddSlotsBasesReaderRule(
    _StdlibBasesReaderRule, name="dataclasses._add_slots"
):
    pass


class _TypingGenericInitSubclassBasesReaderRule(
    _StdlibBasesReaderRule, name="typing._generic_init_subclass"
):
    @classmethod
    def is_unaffected(cls, orders: dict[str, tuple[str, ...]]) -> bool:
        return (
            "typing.Generic" not in orders
            and "typing_extensions.Generic" not in orders
        )


class _TypingInitSubclassBasesReaderRule(
    _StdlibBasesReaderRule, name="typing.__init_subclass__"
):
    @classmethod
    def is_unaffected(cls, orders: dict[str, tuple[str, ...]]) -> bool:
        return (
            "typing.Protocol" not in orders
            and "typing_extensions.Protocol" not in orders
        )


BASES_ATTRIBUTES = frozenset(("__bases__", "__orig_bases__"))
SUBCLASSES_ATTRIBUTE = "__subclasses__"
_KEY_EXTRACTOR_ATTRIBUTE = "__key_extractor__"
_AUTO_REGISTER_METACLASS_SYMBOLS = frozenset(
    (
        "metaclass_registry.AutoRegisterMeta",
        "metaclass_registry.auto_register.AutoRegisterMeta",
    )
)
_MODULE_RETURNING_CALL_SYMBOLS = frozenset(
    (
        "sys.modules.get",
        "importlib.import_module",
    )
)
_NON_TYPE_STDLIB_AND_BUILTIN_INSTANCES = frozenset(
    (
        "argparse.Namespace",
        "types.ModuleType",
        "types.SimpleNamespace",
        "pathlib.Path",
        "pathlib.PurePath",
        "pathlib.PosixPath",
        "pathlib.WindowsPath",
        "dataclasses.Field",
        "builtins.int",
        "builtins.str",
        "builtins.float",
        "builtins.bool",
        "builtins.bytes",
        "builtins.bytearray",
        "builtins.list",
        "builtins.dict",
        "builtins.set",
        "builtins.tuple",
        "builtins.frozenset",
    )
)
_ITERABLE_ANNOTATION_HEADS = frozenset(
    (
        "tuple",
        "list",
        "set",
        "frozenset",
        "Sequence",
        "MutableSequence",
        "Iterable",
        "Collection",
        "AbstractSet",
        "Tuple",
        "List",
        "Set",
        "FrozenSet",
    )
)


class _NameIdReader(ShallowAstNodeProbe):
    """Read the identifier of a bare `ast.Name` node, or `None`."""

    def __init__(self) -> None:
        self.name_id: str | None = None

    def visit_Name(self, node: ast.Name) -> None:
        self.name_id = node.id

    @classmethod
    def read(cls, node: ast.AST) -> str | None:
        reader = cls()
        reader.visit(node)
        return reader.name_id


class _ClassChainStep(ShallowAstNodeProbe):
    """Classify one step up the AST parent chain while resolving an enclosing class qualname."""

    def __init__(self) -> None:
        self.class_name: str | None = None
        self.reached_module = False

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_name = node.name

    def visit_Module(self, node: ast.Module) -> None:
        del node
        self.reached_module = True

    @classmethod
    def owner_symbol(
        cls,
        module: ParsedModule,
        parents: Mapping[ast.AST, ast.AST],
        statement: ast.AST,
    ) -> str | None:
        owner = parents.get(statement)
        if owner is None:
            return None
        step = cls()
        step.visit(owner)
        if step.class_name is None:
            return None
        parts: list[str] = [step.class_name]
        cursor = parents.get(owner)
        while cursor is not None:
            next_step = cls()
            next_step.visit(cursor)
            if next_step.class_name is not None:
                parts.append(next_step.class_name)
                cursor = parents.get(cursor)
                continue
            if next_step.reached_module:
                return f"{module.module_name}.{'.'.join(reversed(parts))}"
            return None
        return None


class _KeyExtractorReadVisitor(ast.NodeVisitor):
    """Detect whether a module reads `__key_extractor__` as an attribute or string key."""

    def __init__(self) -> None:
        self.found = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == _KEY_EXTRACTOR_ATTRIBUTE and LoadContextProbe.is_load_context(
            node.ctx
        ):
            self.found = True
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if node.value == _KEY_EXTRACTOR_ATTRIBUTE:
            self.found = True


@dataclass(frozen=True)
class _KeyExtractorAttributeReads(ParsedModuleSetFact):
    """Whether any scanned module reads `__key_extractor__` directly or by key."""

    has_reads: bool

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> _KeyExtractorAttributeReads:
        for module in modules:
            if _KEY_EXTRACTOR_ATTRIBUTE not in module.source:
                continue
            visitor = _KeyExtractorReadVisitor()
            visitor.visit(module.module)
            if visitor.found:
                return cls(has_reads=True)
        return cls(has_reads=False)


class _ModuleExprChecker(ShallowAstNodeProbe):
    """Check whether an expression directly yields a `ModuleType` (or `ModuleType | None`)."""

    def __init__(self, readers: ClassAttributeReaders, module: ParsedModule) -> None:
        self._readers = readers
        self._module = module
        self.is_module = False

    def visit_Call(self, node: ast.Call) -> None:
        witness = self._readers.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            self._module, node.func, line=node.lineno
        )
        if witness is not None and witness.qualified_name in _MODULE_RETURNING_CALL_SYMBOLS:
            self.is_module = True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        witness = self._readers.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            self._module, node.value, line=node.lineno
        )
        if witness is not None and witness.qualified_name == "sys.modules":
            self.is_module = True

    @classmethod
    def check(
        cls, readers: ClassAttributeReaders, module: ParsedModule, expr: ast.expr
    ) -> bool:
        checker = cls(readers, module)
        checker.visit(expr)
        return checker.is_module


class _StoreRhsExtractor(ShallowAstNodeProbe):
    """Extract the assigned RHS expression when a parent statement binds exactly `target`."""

    def __init__(self, target: ast.AST) -> None:
        self._target = target
        self.rhs: ast.expr | None = None

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and node.targets[0] is self._target:
            self.rhs = node.value

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.target is self._target:
            self.rhs = node.value

    @classmethod
    def read(cls, parent: ast.AST, target: ast.AST) -> ast.expr | None:
        extractor = cls(target)
        extractor.visit(parent)
        return extractor.rhs


class _StaticmethodWrapperReader(ShallowAstNodeProbe):
    """Detect `staticmethod(target)` with a single positional argument."""

    def __init__(self, target: ast.AST) -> None:
        self._target = target
        self.callee: ast.expr | None = None

    def visit_Call(self, node: ast.Call) -> None:
        if not node.keywords and len(node.args) == 1 and node.args[0] is self._target:
            self.callee = node.func

    @classmethod
    def read(cls, parent: ast.AST, target: ast.AST) -> ast.expr | None:
        reader = cls(target)
        reader.visit(parent)
        return reader.callee


class _KeyExtractorBindingChecker(ShallowAstNodeProbe):
    """Detect `__key_extractor__ = <value>` (plain or annotated) inside a class body."""

    def __init__(self, value: ast.AST) -> None:
        self._value = value
        self.matched = False

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            node.value is self._value
            and len(node.targets) == 1
            and _NameIdReader.read(node.targets[0]) == _KEY_EXTRACTOR_ATTRIBUTE
        ):
            self.matched = True

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            node.value is self._value
            and _NameIdReader.read(node.target) == _KEY_EXTRACTOR_ATTRIBUTE
        ):
            self.matched = True

    @classmethod
    def matches(cls, statement: ast.AST, value: ast.AST) -> bool:
        checker = cls(value)
        checker.visit(statement)
        return checker.matched


@dataclass(frozen=True)
class ClassListReads(ParsedModuleSetFact):
    """Every read of one of a class's listed relatives in one state's modules, found
    once for every proof over that state. Each member names the attributes that
    list them and what they list."""

    attributes: ClassVar[frozenset[str]]
    listed: ClassVar[str]

    reads: tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]
    """Each module, the read, and the node it is read in."""

    @classmethod
    def derive(cls, modules: ParsedModuleSet) -> Self:
        found: list[tuple[ParsedModule, ast.expr, ast.AST | None]] = []
        for module in modules:
            if not any(attribute in module.source for attribute in cls.attributes):
                continue
            reads = tuple(cls.found(module.module))
            if not reads:
                continue
            parents = module.syntax_index.parent_index
            found.extend((module, read, parents.get(read)) for read in reads)
        return cls(tuple(found))

    @classmethod
    def found(cls, tree: ast.AST) -> Iterator[ast.expr]:
        for node in ast.walk(tree):
            match node:
                case ast.Attribute(attr=attr, ctx=ast.Load()) if attr in cls.attributes:
                    yield node
                case ast.Call(
                    func=ast.Attribute(attr="get"),
                    args=[ast.Constant(value=str() as key), *_],
                ) if key in cls.attributes:
                    yield node
                case ast.Subscript(
                    slice=ast.Constant(value=str() as key), ctx=ast.Load()
                ) if key in cls.attributes:
                    yield node

    @classmethod
    @cache
    def installed(
        cls, package: str
    ) -> tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]:
        """The same reads in one installed package's source, read and never run:
        found once for a run."""

        located = InstalledModule.source_path(package)
        if located is None:
            raise NeedsInput(
                f"`{package}` declares a class of the ancestry and has no source NRA can read: "
                f"NRA needs a proof that it reads no class's {cls.listed}",
                NeededInput.PROOF,
            )
        root = located.parent
        files = (
            sorted(root.rglob("*.py"))
            if source_path_is_package_init(located)
            else [located]
        )
        found: list[tuple[ParsedModule, ast.expr, ast.AST | None]] = []
        for path in files:
            if not any(attribute in path.read_text() for attribute in cls.attributes):
                continue
            relative = path.relative_to(root).with_suffix("").parts
            parts = relative[:-1] if relative[-1] == "__init__" else relative
            module_name = (
                ".".join((package, *parts))
                if source_path_is_package_init(located)
                else package
            )
            parsed = InstalledModule.parsed(module_name)
            if parsed is None:
                raise NeedsInput(
                    f"{path} names a class's {cls.listed} and NRA cannot read it as `{module_name}`",
                    NeededInput.PROOF,
                )
            reads = tuple(cls.found(parsed.module))
            if not reads:
                continue
            parents = {
                child: parent
                for parent in ast.walk(parsed.module)
                for child in ast.iter_child_nodes(parent)
            }
            found.extend((parsed, read, parents.get(read)) for read in reads)
        return tuple(found)

    @classmethod
    def everywhere(
        cls, snapshot: CodemodSourceSnapshot, installed: frozenset[str]
    ) -> tuple[tuple[ParsedModule, ast.expr, ast.AST | None], ...]:
        """The reads in the repository and in each `installed` package."""

        return (
            *snapshot.module_set.fact(cls).reads,
            *(read for package in sorted(installed) for read in cls.installed(package)),
        )


@dataclass(frozen=True)
class BaseListReads(ClassListReads):
    """Reads of a class's `__bases__` or `__orig_bases__`."""

    attributes = BASES_ATTRIBUTES
    listed = "bases"


@dataclass(frozen=True)
class SubclassListReads(ClassListReads):
    """Reads of a class's `__subclasses__`: the classes that list it as a direct base."""

    attributes = frozenset((SUBCLASSES_ATTRIBUTE,))
    listed = "direct subclasses"


class _BoundScope:
    """Lexical scope enclosing an expression evaluated for a class-receiver bound."""

    def var_guarded_is_dataclass(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> bool:
        del readers, module, name
        return False

    def local_iterable_rhs(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> ast.expr | None:
        del readers, module, name
        return None

    def assigned_local_rhs(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> ast.expr | None:
        del readers, module, name
        return None


class _ModuleBoundScope(_BoundScope):
    """Module-level scope: no enclosing function locals or early-return guards."""


@dataclass(frozen=True)
class _FunctionBoundScope(_BoundScope):
    """Function-level scope owning local single-assignment and guard lookups."""

    node: ast.FunctionDef | ast.AsyncFunctionDef

    def var_guarded_is_dataclass(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> bool:
        return readers._var_guarded_is_dataclass(module, self.node, name)

    def local_iterable_rhs(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> ast.expr | None:
        return readers._single_local_rhs(module, self.node, name)

    def assigned_local_rhs(
        self, readers: ClassAttributeReaders, module: ParsedModule, name: str
    ) -> ast.expr | None:
        return readers._single_assigned_local_rhs(module, self.node, name)


@dataclass(frozen=True)
class ClassAttributeReaders:
    """Reads of one class attribute (`X.<attribute>`, or `vars(X)` for the
    namespace) anywhere in the repository, each judged by the class it reads."""

    snapshot: CodemodSourceSnapshot

    def reaches(
        self, module: ParsedModule, read: ast.expr, indexed: CompactIndexedClass
    ) -> bool:
        """Whether the read can see `indexed`'s own attribute: a read of a named
        class's own entry (`reads_its_own`) sees it only when that class is
        `indexed`, and any other read of a named class only when its order holds
        `indexed`."""

        match read:
            case ast.Attribute(value=receiver) | ast.Call(
                func=ast.Name(id="vars"), args=[receiver]
            ):
                pass
            case _:
                return True
        verdicts = self.snapshot.class_overlap_verdicts
        cache_key = (module.file_path, read.lineno, read.col_offset)
        cached = verdicts._attribute_read_scopes.get(cache_key)
        if cached is None:
            non_type_instance = self.is_non_type_vars_receiver(module, read, receiver)
            if non_type_instance:
                family = None
                mro_family = None
                helper_bound = None
            else:
                family = (
                    self.annotated_family(module, read, receiver)
                    or self.annotated_iterable_family(module, read, receiver)
                    or self.subclass_family(module, read, receiver)
                    or self.guarded_subclass_family(module, read, receiver)
                    or self.classmethod_receiver_family(module, read, receiver)
                )
                mro_family = (
                    None
                    if family is not None
                    else self.mro_owner_family(module, read, receiver)
                )
                helper_bound = (
                    None
                    if family is not None or mro_family is not None
                    else self.private_helper_receiver_bound(module, read, receiver)
                )
            cached = (family, mro_family, non_type_instance, helper_bound)
            verdicts._attribute_read_scopes[cache_key] = cached
        family, mro_family, non_type_instance, helper_bound = cached
        if non_type_instance:
            return False
        if family is not None:
            return self.family_holds(family, indexed)
        if mro_family is not None:
            return self.mro_universe_holds(mro_family, indexed)
        if helper_bound is not None:
            return self._receiver_bound_holds(helper_bound, indexed)
        named = self.named(module, receiver)
        if named is None or verdicts.class_index.class_for(named) is None:
            return True
        if self.reads_its_own(read, named):
            return named == indexed.symbol
        try:
            return indexed.symbol in verdicts.linearized(named)
        except NeedsInput:
            return True

    def reads_its_own(self, read: ast.expr, named: str) -> bool:
        """Whether the read of the named class sees only that class's own entry:
        `X.__bases__`, `X.__dict__` and `vars(X)` always do, and `X.__orig_bases__`
        does when `X`'s header subscripts a base, which sets it in `X`'s namespace;
        otherwise it is the nearest ancestor's."""

        match read:
            case ast.Attribute(attr="__bases__" | "__dict__" | "__subclasses__") | ast.Call():
                return True
            case ast.Attribute(attr="__orig_bases__"):
                indexed = self.snapshot.class_overlap_verdicts.class_index.class_for(
                    named
                )
                if indexed is None:
                    return False
                node = ResolvedClassTarget.from_rewrite_target(
                    self.snapshot,
                    SourceRewriteTarget(
                        file_path=indexed.file_path, qualname=indexed.qualname
                    ),
                ).node
                return any(isinstance(base, ast.Subscript) for base in node.bases)
        return False

    def family_holds(self, family: str, indexed: CompactIndexedClass) -> bool:
        """Whether a value of `type[family]`, `family` or a subclass, can be
        `indexed`: only when `indexed` subclasses `family`, read from its order; a
        family with no known declaration or an order that needs input may hold it."""

        verdicts = self.snapshot.class_overlap_verdicts
        known = (
            verdicts.ancestor(family) is not None
            or NativeMroBase.for_qualified_name(family) is not None
            or (
                family.startswith("builtins.")
                and isinstance(
                    getattr(builtins, family.removeprefix("builtins."), None), type
                )
            )
        )
        if not known:
            return True
        try:
            return family in verdicts.linearized(indexed.symbol)
        except NeedsInput:
            return True

    def annotated_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The scanned class `C` when the receiver is a parameter or local every
        annotation of which is `type[C]`: the read sees only `C` or a subclass."""

        if not isinstance(receiver, ast.Name):
            return None
        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(read)
        while scope is not None and not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            scope = parents.get(scope)
        if scope is None:
            return None
        annotations = [
            argument.annotation
            for argument in (
                *scope.args.posonlyargs,
                *scope.args.args,
                *scope.args.kwonlyargs,
            )
            if argument.arg == receiver.id
        ] + [
            statement.annotation
            for statement in ast.walk(scope)
            if isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == receiver.id
        ]
        families = set()
        for annotation in annotations:
            match annotation:
                case ast.Subscript(
                    value=ast.Name(id="type" | "Type")
                    | ast.Attribute(attr="type" | "Type"),
                    slice=held,
                ):
                    family = self.named(module, held)
                    if (
                        family is None
                        or self.snapshot.class_overlap_verdicts.class_index.class_for(
                            family
                        )
                        is None
                    ):
                        return None
                    families.add(family)
                case _:
                    return None
        return families.pop() if len(families) == 1 else None

    def annotated_iterable_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The scanned class `C` when `receiver` iterates over a parameter or local
        whose every annotation is an iterable of `type[C]` (such as
        `tuple[type[C], ...]` or `Sequence[type[C]]`)."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None:
            return None
        walked = self._loop_iterable_for(module, read, receiver.id, scope)
        if not isinstance(walked, ast.Name):
            return None
        annotations = [
            argument.annotation
            for argument in (
                *scope.args.posonlyargs,
                *scope.args.args,
                *scope.args.kwonlyargs,
            )
            if argument.arg == walked.id
        ] + [
            statement.annotation
            for statement in ast.walk(scope)
            if isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == walked.id
        ]
        if not annotations:
            return None
        families: set[str] = set()
        for annotation in annotations:
            match annotation:
                case ast.Subscript(
                    value=ast.Name(id=head) | ast.Attribute(attr=head),
                    slice=inner,
                ) if head in _ITERABLE_ANNOTATION_HEADS:
                    match inner:
                        case ast.Tuple(elts=[elem, ast.Constant(value=tail)]) if tail is Ellipsis:
                            element = elem
                        case ast.Tuple():
                            return None
                        case _:
                            element = inner
                    match element:
                        case ast.Subscript(
                            value=ast.Name(id="type" | "Type")
                            | ast.Attribute(attr="type" | "Type"),
                            slice=held,
                        ):
                            family = self.named(module, held)
                            if (
                                family is None
                                or self.snapshot.class_overlap_verdicts.class_index.class_for(
                                    family
                                )
                                is None
                            ):
                                return None
                            families.add(family)
                        case _:
                            return None
                case _:
                    return None
        return families.pop() if len(families) == 1 else None

    def _is_non_type_annotation(
        self, module: ParsedModule, annotation: ast.expr | None
    ) -> bool:
        """Whether `annotation` proves its runtime value is an ordinary instance
        (never a `type` / metaclass object whose class namespace `vars(...)` reads)."""

        if annotation is None:
            return False
        match annotation:
            case ast.Constant(value=None):
                return True
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                return self._is_non_type_annotation(
                    module, left
                ) and self._is_non_type_annotation(module, right)
            case ast.Subscript(
                value=ast.Name(id="Optional" | "Union")
                | ast.Attribute(attr="Optional" | "Union"),
                slice=inner,
            ):
                arms = inner.elts if isinstance(inner, ast.Tuple) else (inner,)
                return bool(arms) and all(
                    self._is_non_type_annotation(module, arm) for arm in arms
                )
            case ast.Subscript(
                value=ast.Name(id="type" | "Type")
                | ast.Attribute(attr="type" | "Type"),
            ):
                return False
            case ast.Subscript(value=base):
                return self._is_non_type_annotation(module, base)
            case ast.Name() | ast.Attribute():
                named = self.named(module, annotation)
                if named is None:
                    return False
                if named in _NON_TYPE_STDLIB_AND_BUILTIN_INSTANCES:
                    return True
                verdicts = self.snapshot.class_overlap_verdicts
                if verdicts.class_index.class_for(named) is not None:
                    try:
                        order = verdicts.linearized(named)
                    except NeedsInput:
                        return False
                    return "builtins.type" not in order
                return False
            case _:
                return False

    def _method_parameter_annotation(
        self,
        class_node: ast.ClassDef,
        method_name: str,
        *,
        positional_index: int | None,
        kwonly_name: str | None,
    ) -> ast.expr | None:
        """The annotation on a method's parameter in `class_node`, if declared directly."""

        for stmt in class_node.body:
            if not (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == method_name
            ):
                continue
            if positional_index is not None:
                positional = (*stmt.args.posonlyargs, *stmt.args.args)
                if positional_index < len(positional):
                    return positional[positional_index].annotation
            if kwonly_name is not None:
                for kwarg in stmt.args.kwonlyargs:
                    if kwarg.arg == kwonly_name:
                        return kwarg.annotation
            return None
        return None

    def is_non_type_vars_receiver(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> bool:
        """Whether `vars(receiver)` reads an instance's `__dict__` rather than a
        class namespace, proved either by `receiver`'s own non-`type` annotation
        or (for an unannotated cooperative-super mixin override) by every
        descendant's MRO declaring a non-`type` annotation on that parameter."""

        if not (isinstance(read, ast.Call) and isinstance(receiver, ast.Name)):
            return False
        scope = self._enclosing_function(module, read)
        if scope is None:
            return False
        parents = module.syntax_index.parent_index
        if self._is_comprehension_shadowed(parents, receiver, scope, receiver.id):
            return False
        if self._is_module_bound_local(module, scope, parents, receiver.id):
            return True
        unannotated_rebind = any(
            isinstance(other, ast.Name)
            and other.id == receiver.id
            and isinstance(other.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, other)
            and not (
                isinstance(parents.get(other), ast.AnnAssign)
                and parents.get(other).target is other
            )
            for other in ast.walk(scope)
        )
        if unannotated_rebind:
            return False
        annotations = [
            argument.annotation
            for argument in (
                *scope.args.posonlyargs,
                *scope.args.args,
                *scope.args.kwonlyargs,
            )
            if argument.arg == receiver.id and argument.annotation is not None
        ] + [
            statement.annotation
            for statement in ast.walk(scope)
            if isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and statement.target.id == receiver.id
            and self._in_own_function_scope(scope, parents, statement)
        ]
        if annotations:
            return all(self._is_non_type_annotation(module, ann) for ann in annotations)
        owner = parents.get(scope)
        if not isinstance(owner, ast.ClassDef):
            return False
        if any(
            isinstance(decorator, ast.Name)
            and decorator.id in ("classmethod", "staticmethod")
            for decorator in scope.decorator_list
        ):
            return False
        positional = (*scope.args.posonlyargs, *scope.args.args)
        positional_index: int | None = None
        kwonly_name: str | None = None
        for idx, argument in enumerate(positional):
            if argument.arg == receiver.id:
                positional_index = idx
                break
        if positional_index is None:
            if any(argument.arg == receiver.id for argument in scope.args.kwonlyargs):
                kwonly_name = receiver.id
            else:
                return False
        parts: list[str] = [owner.name]
        parent = parents.get(owner)
        while isinstance(parent, ast.ClassDef):
            parts.append(parent.name)
            parent = parents.get(parent)
        if not isinstance(parent, ast.Module):
            return False
        owner_symbol = f"{module.module_name}.{'.'.join(reversed(parts))}"
        verdicts = self.snapshot.class_overlap_verdicts
        owner_indexed = verdicts.class_index.class_for(owner_symbol)
        if owner_indexed is None:
            return False
        calls_super_same = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == scope.name
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
            and self._in_own_function_scope(scope, parents, node)
            for node in ast.walk(scope)
        )
        if not (calls_super_same or owner_indexed.is_abstract):
            return False
        descendants = tuple(
            desc
            for desc in verdicts.class_index.descendant_symbols(owner_symbol)
            if desc != owner_symbol
        )
        if not descendants:
            return False
        for desc in descendants:
            try:
                mro = verdicts.linearized(desc)
            except NeedsInput:
                return False
            proved_on_mro = False
            for anc_symbol in mro:
                if anc_symbol == owner_symbol:
                    continue
                anc_indexed = verdicts.class_index.class_for(anc_symbol)
                if anc_indexed is None:
                    continue
                anc_node = ResolvedClassTarget.from_rewrite_target(
                    self.snapshot,
                    SourceRewriteTarget(
                        file_path=anc_indexed.file_path, qualname=anc_indexed.qualname
                    ),
                ).node
                ann = self._method_parameter_annotation(
                    anc_node,
                    scope.name,
                    positional_index=positional_index,
                    kwonly_name=kwonly_name,
                )
                if ann is None:
                    continue
                anc_module = self.snapshot.parsed_module_for_source_path(
                    anc_indexed.file_path
                )
                if self._is_non_type_annotation(anc_module, ann):
                    proved_on_mro = True
                    break
            if not proved_on_mro:
                return False
        return True

    def mro_universe_holds(self, family: str, indexed: CompactIndexedClass) -> bool:
        """Whether `indexed` can appear in `cls.__mro__` (or `cls.__bases__`) for
        any scanned class `cls` that is `family` or a descendant of `family`."""

        universe = self.snapshot.class_overlap_verdicts.mro_universe_for_family(family)
        if universe is None:
            return True
        return indexed.symbol in universe

    def _receiver_bound_holds(
        self, bound: ClassReceiverBound, indexed: CompactIndexedClass
    ) -> bool:
        if indexed.symbol in bound.explicit_classes:
            return True
        if any(self.family_holds(family, indexed) for family in bound.families):
            return True
        return bound.dataclass_only and self._class_may_be_dataclass(indexed)

    def _class_ast_node(self, indexed: CompactIndexedClass) -> ast.ClassDef | None:
        """Resolve `indexed`'s AST `ClassDef` from the snapshot or its installed `.py` source."""

        if self.snapshot.class_overlap_verdicts.class_index.class_for(indexed.symbol) is not None:
            return ResolvedClassTarget.from_rewrite_target(
                self.snapshot,
                SourceRewriteTarget(
                    file_path=indexed.file_path, qualname=indexed.qualname
                ),
            ).node
        installed = InstalledModule.parsed(indexed.module_name)
        if installed is None:
            return None
        parts = indexed.qualname.split(".")
        body: list[ast.stmt] = installed.module.body
        target: ast.ClassDef | None = None
        for part in parts:
            found = next(
                (
                    stmt
                    for stmt in body
                    if isinstance(stmt, ast.ClassDef) and stmt.name == part
                ),
                None,
            )
            if found is None:
                return None
            target = found
            body = found.body
        return target

    def _class_may_be_dataclass(self, indexed: CompactIndexedClass) -> bool:
        """Whether `indexed` (or any class in its MRO) may satisfy `dataclasses.is_dataclass`."""

        verdicts = self.snapshot.class_overlap_verdicts
        try:
            order = verdicts.linearized(indexed.symbol)
        except NeedsInput:
            return True
        for anc_sym in order:
            if (native := native_root_type(anc_sym)) is not None:
                if dataclasses.is_dataclass(native):
                    return True
                continue
            anc = verdicts.ancestor(anc_sym)
            if anc is None:
                return True
            if anc.dataclass_declaration.generates_construction:
                return True
            anc_node = self._class_ast_node(anc)
            if anc_node is None or anc_node.decorator_list:
                return True
            for stmt in anc_node.body:
                match stmt:
                    case (
                        ast.FunctionDef(name="__init_subclass__")
                        | ast.AsyncFunctionDef(name="__init_subclass__")
                    ) if (
                        "dataclass" in ast.unparse(stmt)
                        or "__dataclass_fields__" in ast.unparse(stmt)
                    ):
                        return True
            for meta_ref in anc.registry_facts.metaclass_references:
                meta_sym = ".".join(meta_ref.resolved_parts)
                if meta_sym.startswith(("abc.", "builtins.", "metaclass_registry.")):
                    continue
                meta_cls = verdicts.ancestor(meta_sym)
                if meta_cls is None:
                    return True
                meta_node = self._class_ast_node(meta_cls)
                if meta_node is None:
                    return True
                meta_text = ast.unparse(meta_node)
                if "dataclass" in meta_text or "__dataclass_fields__" in meta_text:
                    return True
        return False

    def _is_module_private_function(
        self, module: ParsedModule, func_name: str
    ) -> bool:
        """Whether top-level private helper `func_name` is never imported or read outside `module`."""

        if not func_name.startswith("_"):
            return False
        for other in self.snapshot.parsed_modules:
            if other.file_path == module.file_path:
                continue
            if func_name not in other.source and "import *" not in other.source:
                continue
            for node in ast.walk(other.module):
                match node:
                    case ast.ImportFrom(module=imported_mod, names=aliases):
                        for alias in aliases:
                            if alias.name == func_name:
                                return False
                            if alias.name == "*" and imported_mod == module.module_name:
                                return False
                    case ast.Attribute(attr=attr) if attr == func_name:
                        return False
        return True

    def private_helper_receiver_bound(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> ClassReceiverBound | None:
        """Sound upper bound on `receiver` when `read` sits inside a module-private
        top-level helper whose every call site passes a provably bounded class set."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None or scope not in module.module.body:
            return None
        if not self._is_module_private_function(module, scope.name):
            return None
        parents = module.syntax_index.parent_index
        param_names = [
            arg.arg for arg in (*scope.args.posonlyargs, *scope.args.args)
        ]
        param_name: str | None = None
        is_direct_param = False
        if receiver.id in param_names and not self._is_comprehension_shadowed(
            parents, receiver, scope, receiver.id
        ):
            param_name = receiver.id
            is_direct_param = True
        else:
            walked = self._loop_iterable_for(module, read, receiver.id, scope)
            if isinstance(walked, ast.Name) and walked.id in param_names:
                param_name = walked.id
        if param_name is None:
            return None
        if any(
            self._is_write_or_delete_name(other, param_name)
            and self._in_own_function_scope(scope, parents, other)
            for other in ast.walk(scope)
        ):
            return None
        param_index = param_names.index(param_name)
        call_sites: list[tuple[ast.Call, _BoundScope]] = []
        extra_bounds: list[ClassReceiverBound] = []
        for node in ast.walk(module.module):
            if not (
                isinstance(node, ast.Name)
                and node.id == scope.name
                and isinstance(node.ctx, ast.Load)
            ):
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                enclosing = self._enclosing_function(module, parent)
                call_scope: _BoundScope = (
                    _FunctionBoundScope(enclosing)
                    if enclosing is not None
                    else _ModuleBoundScope()
                )
                call_sites.append((parent, call_scope))
            else:
                extractor_family = self._key_extractor_owner_family(
                    module, parents, node, param_index, is_direct_param
                )
                if extractor_family is None:
                    return None
                extra_bounds.append(
                    ClassReceiverBound(families=frozenset((extractor_family,)))
                )
        combined = ClassReceiverBound()
        for bound in extra_bounds:
            combined = combined.union(bound)
        for call, caller_scope in call_sites:
            arg_expr = self._call_argument_for(call, param_name, param_index)
            if arg_expr is None:
                return None
            arg_bound = self._expr_class_bound(
                module, arg_expr, caller_scope, depth=0, seen=frozenset()
            )
            if arg_bound is None:
                return None
            combined = combined.union(arg_bound)
        return combined

    def _is_module_bound_local(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        parents: Mapping[ast.AST, ast.AST],
        name: str,
    ) -> bool:
        """Whether every binding to non-parameter local `name` in `scope` comes from a
        `ModuleType`-returning expression (`sys.modules.get`, `sys.modules[...]`,
        or `importlib.import_module`), even when `name` is rebound within `scope`."""

        arguments = scope.args
        if any(
            argument.arg == name
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            self._declares_nonlocal_or_global(node, name)
            for node in ast.walk(scope)
        ):
            return False
        stores = [
            node
            for node in ast.walk(scope)
            if self._is_write_or_delete_name(node, name)
            and self._in_own_function_scope(scope, parents, node)
        ]
        if not stores:
            return False
        for store in stores:
            parent = parents.get(store)
            if parent is None:
                return False
            rhs = _StoreRhsExtractor.read(parent, store)
            if rhs is None or not _ModuleExprChecker.check(self, module, rhs):
                return False
        return True

    def _is_auto_register_class(self, symbol: str) -> bool:
        """Whether `symbol` is a non-metaclass class managed by `metaclass_registry.AutoRegisterMeta`."""

        verdicts = self.snapshot.class_overlap_verdicts
        try:
            order = verdicts.linearized(symbol)
        except NeedsInput:
            return False
        if "builtins.type" in order:
            return False
        for anc_sym in order:
            anc = verdicts.ancestor(anc_sym)
            if anc is None:
                continue
            for meta_ref in anc.registry_facts.metaclass_references:
                meta_sym = ".".join(meta_ref.resolved_parts)
                if meta_sym in _AUTO_REGISTER_METACLASS_SYMBOLS:
                    return True
                if verdicts.ancestor(meta_sym) is not None:
                    try:
                        meta_order = verdicts.linearized(meta_sym)
                    except NeedsInput:
                        continue
                    if any(
                        entry in _AUTO_REGISTER_METACLASS_SYMBOLS
                        for entry in meta_order
                    ):
                        return True
        return False

    def _key_extractor_owner_family(
        self,
        module: ParsedModule,
        parents: Mapping[ast.AST, ast.AST],
        load_node: ast.Name,
        param_index: int,
        is_direct_param: bool,
    ) -> str | None:
        """The scanned `AutoRegisterMeta` class `C` when `load_node` binds
        `C.__key_extractor__ = staticmethod(fn)` (or `fn`), `__key_extractor__`
        is never read directly in the repository, and the helper reads its `cls`
        parameter (index 1, called exclusively by `AutoRegisterMeta` on `C` and
        subclasses of `C`)."""

        if not is_direct_param or param_index != 1:
            return None
        if self.snapshot.module_set.fact(_KeyExtractorAttributeReads).has_reads:
            return None
        assigned_value: ast.AST = load_node
        parent = parents.get(load_node)
        if parent is None:
            return None
        callee = _StaticmethodWrapperReader.read(parent, load_node)
        if callee is not None:
            if self.named(module, callee) != "builtins.staticmethod":
                return None
            assigned_value = parent
            parent = parents.get(parent)
            if parent is None:
                return None
        if not _KeyExtractorBindingChecker.matches(parent, assigned_value):
            return None
        owner_symbol = _ClassChainStep.owner_symbol(module, parents, parent)
        if owner_symbol is None:
            return None
        if self.snapshot.class_overlap_verdicts.class_index.class_for(owner_symbol) is None:
            return None
        if not self._is_auto_register_class(owner_symbol):
            return None
        return owner_symbol

    @staticmethod
    def _is_write_or_delete_name(node: ast.AST, name: str) -> bool:
        match node:
            case ast.Name(id=bound, ctx=ast.Store() | ast.Del()) if bound == name:
                return True
        return False

    @staticmethod
    def _call_argument_for(
        call: ast.Call, param_name: str, param_index: int
    ) -> ast.expr | None:
        if any(isinstance(arg, ast.Starred) for arg in call.args):
            return None
        for kw in call.keywords:
            match kw:
                case ast.keyword(arg=None):
                    return None
        for kw in call.keywords:
            if kw.arg == param_name:
                return kw.value
        if param_index < len(call.args):
            return call.args[param_index]
        return None

    def _is_dataclass_call(self, module: ParsedModule, expr: ast.expr) -> ast.expr | None:
        """If `expr` is `is_dataclass(arg)` (resolved to `dataclasses.is_dataclass`), return `arg`."""

        match expr:
            case ast.Call(func=fn, args=[arg], keywords=[]) if self.named(module, fn) == "dataclasses.is_dataclass":
                return arg
        return None

    def _test_requires_dataclass(
        self, module: ParsedModule, test: ast.expr, var_name: str
    ) -> bool:
        conjuncts = (
            test.values
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
            else [test]
        )
        for conjunct in conjuncts:
            arg = self._is_dataclass_call(module, conjunct)
            if isinstance(arg, ast.Name) and arg.id == var_name:
                return True
        return False

    @staticmethod
    def _stmt_is_empty_exit(stmt: ast.stmt) -> bool:
        match stmt:
            case ast.Raise():
                return True
            case ast.Return(value=None | ast.Tuple(elts=[]) | ast.List(elts=[])):
                return True
        return False

    def _var_guarded_is_dataclass(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        var_name: str,
    ) -> bool:
        """Whether `scope` exits early with an empty/None return whenever `not is_dataclass(var_name)`."""

        for stmt in scope.body:
            match stmt:
                case ast.If(test=test, body=if_body, orelse=[]) if (
                    self._stmts_always_exit(if_body)
                    and all(self._stmt_is_empty_exit(s) for s in if_body)
                ):
                    disjuncts = (
                        test.values
                        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or)
                        else [test]
                    )
                    for disjunct in disjuncts:
                        match disjunct:
                            case ast.UnaryOp(op=ast.Not(), operand=inner):
                                arg = self._is_dataclass_call(module, inner)
                                if isinstance(arg, ast.Name) and arg.id == var_name:
                                    return True
        return False

    def _return_type_family(
        self, module: ParsedModule, annotation: ast.expr | None
    ) -> str | None:
        match annotation:
            case ast.Subscript(
                value=ast.Name(id="type" | "Type") | ast.Attribute(attr="type" | "Type"),
                slice=held,
            ):
                family = self.named(module, held)
                if (
                    family is not None
                    and self.snapshot.class_overlap_verdicts.class_index.class_for(family)
                    is not None
                ):
                    return family
        return None

    def _single_assigned_local_rhs(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        name: str,
    ) -> ast.expr | None:
        """The single RHS expression bound to non-parameter local `name` in `scope`,
        when `name` is never rebound or deleted."""

        parents = module.syntax_index.parent_index
        arguments = scope.args
        if any(
            argument.arg == name
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            self._declares_nonlocal_or_global(node, name)
            for node in ast.walk(scope)
        ):
            return None
        stores = [
            node
            for node in ast.walk(scope)
            if self._is_write_or_delete_name(node, name)
            and self._in_own_function_scope(scope, parents, node)
        ]
        if len(stores) != 1:
            return None
        match parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) | ast.AnnAssign(
                target=target, value=value
            ) if target is stores[0] and value is not None:
                return value
        return None

    @staticmethod
    def _declares_nonlocal_or_global(node: ast.AST, name: str) -> bool:
        match node:
            case ast.Global(names=names) | ast.Nonlocal(names=names) if name in names:
                return True
        return False

    def _receiver_type_family(
        self,
        module: ParsedModule,
        expr: ast.expr,
        receiver: ast.Name,
        scope: _BoundScope,
    ) -> str | None:
        family = self.annotated_family(module, expr, receiver)
        if family is not None:
            return family
        rhs = scope.assigned_local_rhs(self, module, receiver.id)
        match rhs:
            case ast.Call(func=ast.Name(id=fn_name)):
                for stmt in module.module.body:
                    match stmt:
                        case ast.FunctionDef(name=found) | ast.AsyncFunctionDef(name=found) if found == fn_name:
                            return self._return_type_family(module, stmt.returns)
        return None

    def _function_return_bound(
        self,
        module: ParsedModule,
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        depth: int,
        seen: frozenset[tuple[str, str]],
    ) -> ClassReceiverBound | None:
        key = (module.file_path, f"{func_node.lineno}:{func_node.name}")
        if key in seen:
            return ClassReceiverBound()
        next_seen = seen | {key}
        returns = [
            node.value
            for node in ast.walk(func_node)
            if isinstance(node, ast.Return)
            and self._enclosing_function(module, node) is func_node
        ]
        if not returns:
            return None
        fn_scope = _FunctionBoundScope(func_node)
        combined = ClassReceiverBound()
        for value in returns:
            if value is None:
                continue
            part = self._expr_class_bound(module, value, fn_scope, depth + 1, next_seen)
            if part is None:
                return None
            combined = combined.union(part)
        return combined

    def _expr_class_bound(
        self,
        module: ParsedModule,
        expr: ast.expr,
        scope: _BoundScope,
        depth: int,
        seen: frozenset[tuple[str, str]],
    ) -> ClassReceiverBound | None:
        if depth > 20:
            return None
        match expr:
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
                combined = ClassReceiverBound()
                for elt in elts:
                    part = self._expr_class_bound(module, elt, scope, depth + 1, seen)
                    if part is None:
                        return None
                    combined = combined.union(part)
                return combined
            case ast.Starred(value=inner):
                return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case (
                ast.GeneratorExp(elt=ast.Name(id=elt_name), generators=gens)
                | ast.ListComp(elt=ast.Name(id=elt_name), generators=gens)
                | ast.SetComp(elt=ast.Name(id=elt_name), generators=gens)
            ) if gens:
                for gen in reversed(gens):
                    if isinstance(gen.target, ast.Name) and gen.target.id == elt_name:
                        if any(
                            self._test_requires_dataclass(module, guard, elt_name)
                            for guard in gen.ifs
                        ):
                            return ClassReceiverBound(dataclass_only=True)
                        return self._expr_class_bound(module, gen.iter, scope, depth + 1, seen)
                return None
            case ast.Name(id=name):
                if scope.var_guarded_is_dataclass(self, module, name):
                    return ClassReceiverBound(dataclass_only=True)
                named = self.named(module, expr)
                if (
                    named is not None
                    and self.snapshot.class_overlap_verdicts.class_index.class_for(named)
                    is not None
                ):
                    return ClassReceiverBound(explicit_classes=frozenset((named,)))
                rhs = scope.local_iterable_rhs(self, module, name)
                if rhs is not None:
                    return self._expr_class_bound(module, rhs, scope, depth + 1, seen)
                return None
            case ast.Call(
                func=ast.Name(id="tuple" | "list" | "set" | "frozenset"),
                args=[inner],
                keywords=[],
            ):
                return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="dict"), attr="fromkeys"),
                args=[inner],
                keywords=[],
            ):
                return self._expr_class_bound(module, inner, scope, depth + 1, seen)
            case ast.Call(func=ast.Name(id=fn_name)):
                for stmt in module.module.body:
                    match stmt:
                        case ast.FunctionDef(name=found) | ast.AsyncFunctionDef(name=found) if found == fn_name:
                            return self._function_return_bound(module, stmt, depth, seen)
                return None
            case ast.Call(func=ast.Attribute(value=ast.Name() as recv, attr=method_name)):
                family = self._receiver_type_family(module, expr, recv, scope)
                if family is None:
                    return None
                verdicts = self.snapshot.class_overlap_verdicts
                members = (family, *verdicts.class_index.descendant_symbols(family))
                found_method = False
                combined = ClassReceiverBound()
                for member_sym in members:
                    member_cls = verdicts.class_index.class_for(member_sym)
                    if member_cls is None:
                        return None
                    member_node = ResolvedClassTarget.from_rewrite_target(
                        self.snapshot,
                        SourceRewriteTarget(
                            file_path=member_cls.file_path, qualname=member_cls.qualname
                        ),
                    ).node
                    member_mod = self.snapshot.parsed_module_for_source_path(
                        member_cls.file_path
                    )
                    for stmt in member_node.body:
                        match stmt:
                            case ast.FunctionDef(name=found) | ast.AsyncFunctionDef(name=found) if found == method_name:
                                found_method = True
                                part = self._function_return_bound(
                                    member_mod, stmt, depth, seen
                                )
                                if part is None:
                                    return None
                                combined = combined.union(part)
                return combined if found_method else None
        return None

    @staticmethod
    def _enclosing_function(
        module: ParsedModule, node: ast.AST
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        parents = module.syntax_index.parent_index
        scope: ast.AST | None = parents.get(node)
        while scope is not None and not isinstance(
            scope, (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            scope = parents.get(scope)
        return scope

    @staticmethod
    def _in_own_function_scope(
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        parents: Mapping[ast.AST, ast.AST],
        node: ast.AST,
    ) -> bool:
        current = parents.get(node)
        while current is not None and current is not scope:
            if isinstance(
                current, NestedScope.members
            ):
                return False
            if isinstance(current, ast.comprehension) and any(
                bound is node for bound in ast.walk(current.target)
            ):
                return False
            current = parents.get(current)
        return current is scope

    @staticmethod
    def _is_comprehension_shadowed(
        parents: Mapping[ast.AST, ast.AST],
        node: ast.AST,
        scope: ast.AST,
        name: str,
    ) -> bool:
        current = parents.get(node)
        while current is not None and current is not scope:
            if isinstance(
                current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ) and any(
                isinstance(bound, ast.Name) and bound.id == name
                for generator in current.generators
                for bound in ast.walk(generator.target)
            ):
                return True
            current = parents.get(current)
        return False

    def _classmethod_owner_family(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        node: ast.Name,
    ) -> str | None:
        """The scanned enclosing class `C` when `node` names the un-rebound first
        parameter (`cls`) of `__init_subclass__` or a `@classmethod` declared on `C`."""

        parents = module.syntax_index.parent_index
        owner = parents.get(scope)
        positional = (*scope.args.posonlyargs, *scope.args.args)
        is_classmethod = scope.name == "__init_subclass__" or any(
            isinstance(decorator, ast.Name) and decorator.id == "classmethod"
            for decorator in scope.decorator_list
        )
        if not (
            isinstance(owner, ast.ClassDef)
            and is_classmethod
            and positional
            and positional[0].arg == node.id
            and not self._is_comprehension_shadowed(parents, node, scope, node.id)
        ):
            return None
        if any(
            isinstance(other, ast.Name)
            and other.id == node.id
            and isinstance(other.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, other)
            for other in ast.walk(scope)
        ):
            return None
        parts: list[str] = [owner.name]
        parent = parents.get(owner)
        while isinstance(parent, ast.ClassDef):
            parts.append(parent.name)
            parent = parents.get(parent)
        if not isinstance(parent, ast.Module):
            return None
        family = f"{module.module_name}.{'.'.join(reversed(parts))}"
        if self.snapshot.class_overlap_verdicts.class_index.class_for(family) is None:
            return None
        return family

    def classmethod_receiver_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The scanned class `C` when `receiver` is the `cls` parameter of
        `C.__init_subclass__` or a `@classmethod` on `C`."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None:
            return None
        return self._classmethod_owner_family(module, scope, receiver)

    def _single_local_rhs(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        name: str,
    ) -> ast.expr | None:
        """The single RHS expression bound to non-parameter local `name` in `scope`,
        when `name` is never mutated after binding."""

        parents = module.syntax_index.parent_index
        arguments = scope.args
        if any(
            argument.arg == name
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            isinstance(node, SCOPE_DECLARATION_NODES) and name in node.names
            for node in ast.walk(scope)
        ):
            return None
        stores = [
            node
            for node in ast.walk(scope)
            if isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, node)
        ]
        if len(stores) != 1:
            return None
        match parents.get(stores[0]):
            case ast.Assign(targets=[target], value=value) | ast.AnnAssign(
                target=target, value=value
            ) if target is stores[0] and value is not None:
                rhs = value
            case _:
                return None
        immutable = isinstance(rhs, ast.GeneratorExp) or (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Name)
            and rhs.func.id in ("tuple", "frozenset")
            and not any(
                isinstance(other, ast.Name)
                and other.id == rhs.func.id
                and isinstance(other.ctx, (ast.Store, ast.Del))
                for other in ast.walk(scope)
            )
        )
        if immutable:
            return rhs
        for node in ast.walk(scope):
            if not (
                isinstance(node, ast.Name)
                and node.id == name
                and isinstance(node.ctx, ast.Load)
                and not self._is_comprehension_shadowed(parents, node, scope, name)
            ):
                continue
            parent = parents.get(node)
            match parent:
                case (
                    ast.For(iter=it)
                    | ast.comprehension(iter=it)
                ) if it is node:
                    continue
                case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[comp]) if comp is node:
                    continue
                case ast.Subscript(value=val, ctx=ast.Load()) if val is node:
                    continue
                case ast.Call(
                    func=ast.Name(id="len" | "any" | "all" | "iter" | "reversed" | "tuple" | "frozenset" | "list" | "set"),
                    args=[arg],
                    keywords=[],
                ) if arg is node:
                    continue
                case _:
                    return None
        return rhs

    def _worklist_seed(
        self,
        module: ParsedModule,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        var_name: str,
    ) -> ast.expr | None:
        """The `X.__subclasses__()` seeding the descendants walk `var_name` is popped
        from: `var_name` is bound once, to `W.pop(...)`; `W` once, to
        `list(X.__subclasses__())`; and `W` is otherwise only popped, tested by
        `while`, or grown by `W.extend(var_name.__subclasses__())`, so every element
        is a subclass of `X`."""

        popped_from = self._method_receiver(
            self._single_assigned_local_rhs(module, scope, var_name), "pop"
        )
        for worklist in NameExpression.within((popped_from,)):
            seeded = self._single_assigned_local_rhs(module, scope, worklist.id)
            seed = self._listed_subclasses(seeded)
            if seed is None:
                return None
            parents = module.syntax_index.parent_index
            binding = parents.get(seeded)
            for name in NameExpression.within(ast.walk(scope)):
                if name.id != worklist.id or parents.get(name) is binding:
                    continue
                use = parents.get(name)
                call = parents.get(use)
                if not (
                    self._method_receiver(call, "pop") is name
                    or any(block.test is name for block in ConditionalBlock.within((use,)))
                    or (
                        self._method_receiver(call, "extend") is name
                        and self._grows_by(call, var_name)
                    )
                ):
                    return None
            return seed
        return None

    @staticmethod
    def _method_receiver(node: ast.AST | None, method: str) -> ast.expr | None:
        """`R` when `node` is a call `R.method(...)`."""

        for call in CallExpression.within((node,)):
            for access in AttributeAccess.within((call.func,)):
                if access.attr == method:
                    return access.value
        return None

    @classmethod
    def _subclasses_receiver(cls, node: ast.AST | None) -> ast.expr | None:
        """`R` when `node` is `R.__subclasses__()`."""

        for call in CallExpression.within((node,)):
            if not call.args and not call.keywords:
                return cls._method_receiver(call, "__subclasses__")
        return None

    @classmethod
    def _listed_subclasses(cls, node: ast.AST | None) -> ast.expr | None:
        """`X.__subclasses__()` when `node` is `list(X.__subclasses__())`."""

        for call in CallExpression.within((node,)):
            if (
                any(function.id == "list" for function in NameExpression.within((call.func,)))
                and len(call.args) == 1
                and not call.keywords
                and cls._subclasses_receiver(call.args[0]) is not None
            ):
                return call.args[0]
        return None

    @classmethod
    def _grows_by(cls, node: ast.AST | None, var_name: str) -> bool:
        """Whether `node` is a call whose one argument is `var_name.__subclasses__()`."""

        for call in CallExpression.within((node,)):
            if len(call.args) == 1 and not call.keywords:
                return any(
                    receiver.id == var_name
                    for receiver in NameExpression.within(
                        (cls._subclasses_receiver(call.args[0]),)
                    )
                )
        return False

    def _loop_iterable_for(
        self,
        module: ParsedModule,
        read: ast.expr,
        var_name: str,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> ast.expr | None:
        """The iterable expression that loop/comprehension variable `var_name`
        ranges over at `read`, respecting Python 3 comprehension lexical scopes."""

        parents = module.syntax_index.parent_index
        current = parents.get(read)
        while current is not None and current is not scope:
            if isinstance(
                current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
            ):
                return None
            if isinstance(
                current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
            ):
                for generator in reversed(current.generators):
                    if isinstance(generator.target, ast.Name) and generator.target.id == var_name:
                        return generator.iter
                    if any(
                        isinstance(bound, ast.Name) and bound.id == var_name
                        for bound in ast.walk(generator.target)
                    ):
                        return None
            current = parents.get(current)
        if current is not scope:
            return None
        arguments = scope.args
        if any(
            argument.arg == var_name
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                *(extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None),
            )
        ) or any(
            isinstance(node, SCOPE_DECLARATION_NODES) and var_name in node.names
            for node in ast.walk(scope)
        ):
            return None
        stores = [
            node
            for node in ast.walk(scope)
            if isinstance(node, ast.Name)
            and node.id == var_name
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, node)
        ]
        if len(stores) != 1:
            return None
        match parents.get(stores[0]):
            case ast.For(target=target, iter=walked) if target is stores[0]:
                return walked
        return None

    def _mro_source_family(
        self,
        module: ParsedModule,
        expr: ast.expr,
        scope: ast.FunctionDef | ast.AsyncFunctionDef,
        depth: int = 0,
    ) -> str | None:
        """The scanned class `C` when every element of iterable `expr` comes from
        `cls.__mro__` or `cls.__bases__` for a `cls` of family `C`."""

        if depth > 4:
            return None
        match expr:
            case ast.Call(
                func=ast.Name(id="reversed" | "tuple" | "list" | "set" | "frozenset"),
                args=[inner],
                keywords=[],
            ):
                return self._mro_source_family(module, inner, scope, depth + 1)
            case ast.Subscript(value=inner, slice=ast.Slice()):
                return self._mro_source_family(module, inner, scope, depth + 1)
            case (
                ast.GeneratorExp(
                    elt=ast.Name(id=elt_name),
                    generators=[ast.comprehension(target=ast.Name(id=target_name), iter=inner)],
                )
                | ast.ListComp(
                    elt=ast.Name(id=elt_name),
                    generators=[ast.comprehension(target=ast.Name(id=target_name), iter=inner)],
                )
                | ast.SetComp(
                    elt=ast.Name(id=elt_name),
                    generators=[ast.comprehension(target=ast.Name(id=target_name), iter=inner)],
                )
            ) if elt_name == target_name:
                return self._mro_source_family(module, inner, scope, depth + 1)
            case ast.Name(id=local_name):
                rhs = self._single_local_rhs(module, scope, local_name)
                if rhs is None:
                    return None
                return self._mro_source_family(module, rhs, scope, depth + 1)
            case ast.Attribute(value=cls_expr, attr="__mro__" | "__bases__"):
                if isinstance(cls_expr, ast.Name):
                    owner_family = self._classmethod_owner_family(module, scope, cls_expr)
                    if owner_family is not None:
                        return owner_family
                family = self.annotated_family(
                    module, expr, cls_expr
                ) or self.subclass_family(module, expr, cls_expr)
                if family is not None:
                    return family
                named = self.named(module, cls_expr)
                if (
                    named is not None
                    and self.snapshot.class_overlap_verdicts.class_index.class_for(named)
                    is not None
                ):
                    return named
        return None

    def mro_owner_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The scanned class `C` when `receiver` iterates over `cls.__mro__` (or
        a filtered sequence derived from it, such as `added = tuple(o for o in cls.__mro__ if ...)`)
        where `cls` belongs to family `C`."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None:
            return None
        walked = self._loop_iterable_for(module, read, receiver.id, scope)
        if walked is None:
            return None
        return self._mro_source_family(module, walked, scope)

    def subclass_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The scanned class `C` when the receiver is the one variable of a loop over
        `X.__subclasses__()`, or an element popped from a descendants walk seeded by
        it (`_worklist_seed`), and `X` is `C`: a class the module names, or the `cls`
        of a classmethod / `__init_subclass__` `C` declares. `X.__subclasses__()`
        lists subclasses of `X`, and `cls` is `C` or a subclass, so the read sees only
        subclasses of `C`."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None:
            return None
        walked = self._loop_iterable_for(
            module, read, receiver.id, scope
        ) or self._worklist_seed(module, scope, receiver.id)
        if walked is None:
            return None
        match walked:
            case ast.Call(
                func=ast.Attribute(value=listed, attr="__subclasses__"),
                args=[],
                keywords=[],
            ):
                pass
            case _:
                return None
        if isinstance(listed, ast.Name):
            owner_family = self._classmethod_owner_family(module, scope, listed)
            if owner_family is not None:
                return owner_family
        family = self.named(module, listed)
        if (
            family is None
            or self.snapshot.class_overlap_verdicts.class_index.class_for(family)
            is None
        ):
            return None
        return family

    @staticmethod
    def _stmts_always_exit(body: list[ast.stmt]) -> bool:
        for stmt in body:
            if isinstance(stmt, EXIT_STATEMENT_NODES):
                return True
            if isinstance(stmt, ast.If) and stmt.orelse:
                if ClassAttributeReaders._stmts_always_exit(
                    stmt.body
                ) and ClassAttributeReaders._stmts_always_exit(stmt.orelse):
                    return True
        return False

    def _issubclass_guard_target(
        self, module: ParsedModule, test: ast.expr, receiver_name: str
    ) -> str | None:
        match test:
            case ast.Call(
                func=ast.Name(id="issubclass"),
                args=[ast.Name(id=tested), guard_expr],
                keywords=[],
            ) if tested == receiver_name:
                return self.named(module, guard_expr)
            case ast.BoolOp(op=ast.And(), values=values):
                for value in values:
                    found = self._issubclass_guard_target(module, value, receiver_name)
                    if found is not None:
                        return found
        return None

    def guarded_subclass_family(
        self, module: ParsedModule, read: ast.expr, receiver: ast.expr
    ) -> str | None:
        """The class `C` when the read is dominated by an `issubclass(receiver, C)`
        check: either inside `if issubclass(receiver, C):` or after an early-exit
        `if not issubclass(receiver, C): return/raise` in the same function."""

        if not isinstance(receiver, ast.Name):
            return None
        scope = self._enclosing_function(module, read)
        if scope is None:
            return None
        parents = module.syntax_index.parent_index
        if self._is_comprehension_shadowed(parents, read, scope, receiver.id):
            return None
        if any(
            isinstance(other, ast.Name)
            and other.id == receiver.id
            and isinstance(other.ctx, (ast.Store, ast.Del))
            and self._in_own_function_scope(scope, parents, other)
            for other in ast.walk(scope)
        ):
            return None
        cursor: ast.AST = read
        parent = parents.get(cursor)
        while parent is not None and parent is not scope:
            if isinstance(parent, ast.If):
                if cursor in parent.body:
                    found = self._issubclass_guard_target(
                        module, parent.test, receiver.id
                    )
                    if found is not None:
                        return found
            for attr_name in ("body", "orelse", "finalbody"):
                stmts = getattr(parent, attr_name, None)
                if isinstance(stmts, list) and cursor in stmts:
                    idx = stmts.index(cursor)
                    for prior in stmts[:idx]:
                        match prior:
                            case ast.If(
                                test=ast.UnaryOp(op=ast.Not(), operand=inner),
                                body=if_body,
                                orelse=[],
                            ) if self._stmts_always_exit(if_body):
                                found = self._issubclass_guard_target(
                                    module, inner, receiver.id
                                )
                                if found is not None:
                                    return found
            cursor = parent
            parent = parents.get(cursor)
        if isinstance(cursor, ast.stmt) and cursor in scope.body:
            idx = scope.body.index(cursor)
            for prior in scope.body[:idx]:
                match prior:
                    case ast.If(
                        test=ast.UnaryOp(op=ast.Not(), operand=inner),
                        body=if_body,
                        orelse=[],
                    ) if self._stmts_always_exit(if_body):
                        found = self._issubclass_guard_target(
                            module, inner, receiver.id
                        )
                        if found is not None:
                            return found
        return None

    def named(self, module: ParsedModule, node: ast.expr) -> str | None:
        """The class or function a name or attribute chain spells in `module`: an
        imported or builtin one, or a class the module itself declares."""

        verdicts = self.snapshot.class_overlap_verdicts
        witness = self.snapshot.module_binding_proof.reference_or_builtin_witness_at(
            module, node, line=node.lineno
        )
        if witness is None:
            local = (
                verdicts.ancestor(f"{module.module_name}.{node.id}")
                if isinstance(node, ast.Name)
                else None
            )
            return None if local is None else local.symbol
        indexed = verdicts.ancestor(witness.qualified_name)
        return witness.qualified_name if indexed is None else indexed.symbol


@dataclass(frozen=True)
class ClassListReaders(ClassAttributeReaders, ABC):
    """Readers of a list a class holds of its relatives (`ClassListReads`): every
    read that reaches the class either provably misses the change, or is named."""

    reads: ClassVar[type[ClassListReads]]

    def require_unread(
        self,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
        installed: frozenset[str] = frozenset(),
    ) -> None:
        """The reads are the repository's and those of each `installed` package: the
        packages that declare a class or metaclass of the ancestry. Their code runs
        as a class is created and holds it afterwards (a registry, a descendants
        walk, an installed base's classmethod called through this class), so a read
        anywhere in them may be a read of this class's list."""

        NeedsInput.refuse_all(
            [
                NeedsInput(self.seen(module, read, node, indexed, changed), NeededInput.PROOF)
                for module, read, node in self.reads.everywhere(self.snapshot, installed)
                if self.reaches(module, read, indexed)
                and not self.misses(module, read, node, indexed, changed)
            ]
        )

    def misses(
        self,
        module: ParsedModule,
        read: ast.expr,
        node: ast.AST | None,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
    ) -> bool:
        """Whether a read that reaches `indexed` provably does not see the change: a
        read of the list itself may always see it."""

        del module, read, node, indexed, changed
        return False

    @abstractmethod
    def seen(
        self,
        module: ParsedModule,
        read: ast.expr,
        node: ast.AST | None,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
    ) -> str:
        """What the read may see, and what NRA needs to change the class anyway."""


class BasesReaders(ClassListReaders):
    """Every read of a class's `__bases__` or `__orig_bases__`. `changed` holds
    every base the class gains or loses, and every kept one whose place moves."""

    reads = BaseListReads

    def misses(
        self,
        module: ParsedModule,
        read: ast.expr,
        node: ast.AST | None,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
    ) -> bool:
        """The read tests a named class none of `changed` is, keeps only bases that
        subclass a named class none of `changed` subclasses, or is a pydantic or
        stdlib reader the change leaves alone."""

        verdicts = self.snapshot.class_overlap_verdicts
        orders = {symbol: verdicts.linearized(symbol) for symbol in changed}
        return (
            self._pydantic_v2_read_unaffected(module, indexed, orders)
            or self._stdlib_read_unaffected(module, read, orders)
            or self.unaffected(module, read, node, orders)
        )

    def seen(
        self,
        module: ParsedModule,
        read: ast.expr,
        node: ast.AST | None,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
    ) -> str:
        return (
            f"{module.file_path}:{read.lineno} `{ast.unparse(node or read)}` reads bases, and "
            f"changing {', '.join(f'`{symbol.rpartition(".")[2]}`' for symbol in sorted(changed))} "
            f"in `{indexed.qualname}`'s bases could change what it sees"
        )

    def _pydantic_v2_read_unaffected(
        self,
        module: ParsedModule,
        indexed: CompactIndexedClass,
        orders: dict[str, tuple[str, ...]],
    ) -> bool:
        """Pydantic v2 internal base readers that leave a non-`BaseModel`, non-`Generic`
        base drop on an ordinary v2 `BaseModel` subclass unchanged:
        - `pydantic._internal._decorators`: `get_bases` runs only for `TypedDict` (regular
          classes take `tp.__mro__`) or pydantic dataclasses;
        - `pydantic._internal._fields`: `collect_model_fields` only merges
          `getattr(base, '__pydantic_fields__', None)` across `cls.__bases__`;
        - `pydantic.dataclasses` and `pydantic.v1.*`: disjoint from v2 `BaseModel`."""

        mod = module.module_name
        if not (
            mod
            in (
                "pydantic._internal._decorators",
                "pydantic._internal._fields",
                "pydantic.dataclasses",
            )
            or mod.startswith("pydantic.v1.")
        ):
            return False
        verdicts = self.snapshot.class_overlap_verdicts
        try:
            indexed_order = verdicts.linearized(indexed.symbol)
        except NeedsInput:
            return False
        if "pydantic.main.BaseModel" not in indexed_order:
            return False
        if "typing.TypedDict" in indexed_order or "typing_extensions.TypedDict" in indexed_order:
            return False
        node = ResolvedClassTarget.from_rewrite_target(
            self.snapshot,
            SourceRewriteTarget(
                file_path=indexed.file_path, qualname=indexed.qualname
            ),
        ).node
        if node.decorator_list:
            return False
        return all(
            symbol != "typing.Generic"
            and "pydantic.main.BaseModel" not in order
            for symbol, order in orders.items()
        )

    def _stdlib_read_unaffected(
        self,
        module: ParsedModule,
        read: ast.expr,
        orders: dict[str, tuple[str, ...]],
    ) -> bool:
        """CPython standard-library `__bases__` readers that are invariant under a
        C3-preserving restated-base drop:
        - `abc.update_abstractmethods`: unions `__abstractmethods__` over `cls.__bases__`,
          which is preserved by every surviving branch holding the restated ancestor;
        - `typing._generic_init_subclass`: checks only `Generic` / `Generic[...]` in
          `cls.__bases__`, unaffected when `typing.Generic` is not among `dropped`;
        - `dataclasses._add_slots`: recreates the slotted class from `cls.__bases__`,
          which produces the identical MRO when the dropped base is restated."""

        scope = self._enclosing_function(module, read)
        if scope is None:
            return False
        return _StdlibBasesReaderRule.check(module.module_name, scope.name, orders)

    def unaffected(
        self,
        module: ParsedModule,
        read: ast.expr,
        parent: ast.AST | None,
        orders: dict[str, tuple[str, ...]],
    ) -> bool:
        match parent:
            case ast.Compare(
                left=tested, ops=[ast.In() | ast.NotIn()], comparators=[comparator]
            ) if comparator is read:
                named = self.named(module, tested)
                return named is not None and named not in orders
            case ast.comprehension(
                iter=iterated, target=ast.Name(id=element), ifs=tests
            ) if iterated is read:
                return any(
                    self.excludes(module, test, element, orders) for test in tests
                )
        return False

    def excludes(
        self,
        module: ParsedModule,
        test: ast.expr,
        element: str,
        orders: dict[str, tuple[str, ...]],
    ) -> bool:
        """Whether `test` is false for each dropped base: a conjunct that keeps only
        subclasses of a named class no dropped base subclasses, or only generic
        aliases, which a plain base never is."""

        conjuncts = (
            test.values
            if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
            else [test]
        )
        for conjunct in conjuncts:
            match conjunct:
                case ast.Call(
                    func=ast.Name(id="issubclass"),
                    args=[ast.Name(id=subject), owner],
                    keywords=[],
                ) if subject == element:
                    named = self.named(module, owner)
                    if named is not None and all(
                        named not in order for order in orders.values()
                    ):
                        return True
                case ast.Call(
                    func=ast.Name(id="isinstance"),
                    args=[
                        ast.NamedExpr(
                            value=ast.Call(
                                func=origin, args=[ast.Name(id=subject)], keywords=[]
                            )
                        ),
                        ast.Name(id="type"),
                    ],
                    keywords=[],
                ) if (
                    subject == element
                    and self.named(module, origin) == "typing.get_origin"
                ):
                    return True
        return False


class SubclassesReaders(ClassListReaders):
    """Every read of a class's `__subclasses__()`: the classes that list it as a
    direct base. A class moved to other bases leaves one base's list and joins
    another's, while every order, lookup and `isinstance` the move proves stays.
    `changed` holds the classes that join or leave `indexed`'s list."""

    reads = SubclassListReads

    def seen(
        self,
        module: ParsedModule,
        read: ast.expr,
        node: ast.AST | None,
        indexed: CompactIndexedClass,
        changed: frozenset[str],
    ) -> str:
        moved = ", ".join(f"`{symbol.rpartition('.')[2]}`" for symbol in sorted(changed))
        return (
            f"{module.file_path}:{read.lineno} `{ast.unparse(node or read)}` lists "
            f"`{indexed.qualname}`'s direct subclasses, which {moved} would join or leave: "
            "NRA needs a proof nothing relies on that list, or a change that keeps it"
        )


__all__ = (
    "BASES_ATTRIBUTES",
    "SUBCLASSES_ATTRIBUTE",
    "BaseListReads",
    "BasesReaders",
    "ClassAttributeReaders",
    "ClassListReaders",
    "ClassListReads",
    "SubclassListReads",
    "SubclassesReaders",
)
