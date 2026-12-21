"""Leaf records, schema constants, and pure helpers for `nra query`."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member

import builtins
import difflib
import hashlib
import re
import sys
from abc import ABC
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from heapq import nsmallest
from pathlib import Path
from typing import ClassVar, Self

from metaclass_registry import AutoRegisterMeta

from nominal_refactor_advisor.declared_family import ForeignTypeRegistration
from nominal_refactor_advisor.value_graph import FastSlottedState

_PACKAGE_IMPORT = re.compile(r"^\s*(?:from|import)\s+(nominal_refactor_advisor(?:\.\w+)*)", re.M)


@cache
def query_cache_revision(builder: str = "nominal_refactor_advisor.query_index") -> str:
    """What a cached index was built by: a digest of the source of `builder` and of every package
    module it imports, followed transitively. It changes exactly when the code that builds the
    records changes, so nobody bumps a number by hand (a forgotten bump served a stale index on
    2026-12-09). The closure is read from source text, not from what this process happened to
    import, so every entry point computes the same revision."""

    package = Path(__file__).parent
    sources: dict[str, bytes] = {}
    pending = [builder]
    for name in _walk(pending):
        path = _package_module_path(package, name)
        if name in sources or path is None:
            continue
        sources[name] = path.read_bytes()
        pending.extend(_PACKAGE_IMPORT.findall(sources[name].decode("utf-8")))
    digest = hashlib.sha256()
    for name in sorted(sources):
        digest.update(name.encode())
        digest.update(sources[name])
    return digest.hexdigest()[:16]


def _package_module_path(package: Path, name: str) -> Path | None:
    """The source file of package module `name`, or None for a name imported from a module
    (`from nominal_refactor_advisor.source_location import SourceLocation` names a class, not a module)."""

    relative = Path(*name.split(".")[1:])
    for candidate in (package / relative / "__init__.py", (package / relative).with_suffix(".py")):
        if candidate.is_file():
            return candidate
    return None


def _walk(pending: list[str]) -> Iterator[str]:
    """Pop names off `pending` until it is empty; callers append to it as they go."""
    while pending:
        yield pending.pop()


_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_STDLIB_ROOTS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    sys.builtin_module_names
)
_TOKEN_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")
_WORDS_ACRONYM_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORDS_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_NON_CLASS_TYPE_NAMES: frozenset[str] = frozenset(
    {
        "Any",
        "Callable",
        "ClassVar",
        "Final",
        "Generic",
        "Iterable",
        "Iterator",
        "Literal",
        "Mapping",
        "MutableMapping",
        "MutableSequence",
        "MutableSet",
        "None",
        "Optional",
        "Protocol",
        "Self",
        "Sequence",
        "Type",
        "TypeVar",
        "Union",
        "bool",
        "bytes",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
        "type",
    }
)
_TYPE_WRAPPER_NAMES: frozenset[str] = frozenset(
    {"Annotated", "ClassVar", "Final", "Optional", "Type", "type"}
)
_MAPPING_VALUE_WRAPPERS: frozenset[str] = frozenset(
    {"ChainMap", "DefaultDict", "Dict", "Mapping", "MutableMapping", "OrderedDict", "defaultdict", "dict"}
)
"""Mappings: subscripting or `.values()` / `.items()` yields the value type, their second argument."""
_CALLABLE_MEMBER_KINDS: frozenset[str] = frozenset({"classmethod", "method", "staticmethod"})
_SIGNATURE_KEEPING_DECORATORS: frozenset[str] = frozenset(
    {"abstractmethod", "cached_property", "classmethod", "override", "property", "staticmethod"}
)
"""Decorators that leave a function's parameters as written; any other may wrap them."""
"""Member kinds whose plain attribute read is a callable, not the value its call returns."""
SELF_TYPE_SENTINEL = "Self"
"""Placeholder in method return types resolved to the receiver class via `class_member_types`."""
_MAPPING_VALUE_MARK = "{"
"""Prefix on a mapping's element type: `dict[str, X]` records `{X`. Indexing it or reading
`.values()`/`.items()` gives `X`; iterating it gives the keys, which carry no recorded type."""


def mapping_value_type(elem: str) -> str:
    """What indexing a container with element type `elem` gives: a mapping's value."""
    return elem.removeprefix(_MAPPING_VALUE_MARK)


def iterated_type(elem: str) -> str:
    """What iterating a container with element type `elem` gives: nothing known for a mapping."""
    return "" if elem.startswith(_MAPPING_VALUE_MARK) else elem


_MAPPING_VALUE_VIEWS: frozenset[str] = frozenset({"items", "values"})
"""Mapping methods whose iteration carries the mapping's value type (`.items()` in its second slot)."""
_CONTAINER_ELEMENT_WRAPPERS: frozenset[str] = frozenset(
    {
        "AbstractSet",
        "Collection",
        "FrozenSet",
        "Iterable",
        "Iterator",
        "List",
        "MutableSequence",
        "Sequence",
        "Set",
        "Tuple",
        "deque",
        "frozenset",
        "list",
        "set",
        "tuple",
    }
)
_ENUM_BASE_NAMES: frozenset[str] = frozenset(
    {"Enum", "Flag", "IntEnum", "IntFlag", "StrEnum"}
)
_EXTERNAL_BASE_SKIP_NAMES: frozenset[str] = frozenset(
    {
        "ABC",
        "BaseException",
        "Enum",
        "Exception",
        "Flag",
        "Generic",
        "IntEnum",
        "IntFlag",
        "NamedTuple",
        "Protocol",
        "StrEnum",
        "TypedDict",
        "dict",
        "frozenset",
        "int",
        "list",
        "object",
        "set",
        "str",
        "tuple",
    }
)
_CLASS_FACTORY_METHOD_PREFIXES: tuple[str, ...] = (
    "from_",
    "for_",
    "of",
    "member_named",
    "member_or_default",
    "recorded_member",
)
_FAMILY_ITER_METHOD_NAMES: frozenset[str] = frozenset(
    {"members", "members_with", "all_members", "concrete_members", "subclasses"}
)
_MEMBER_ROSTER_ATTR_NAMES: frozenset[str] = frozenset({"declared_name", "value"})
_MAX_ROSTER_LITERAL_ITEMS = 64
_CLI_FLAG_RE = re.compile(r"(?:^|[\s'\"=,(])(--[a-zA-Z][a-zA-Z0-9_-]{1,})")
_CLI_SCRIPT_RE = re.compile(
    r"(?:[A-Za-z0-9_./-]+\.py\b|-m\s+[A-Za-z_][A-Za-z0-9_.]*)"
)
_CLI_RUNNER_TOKENS: frozenset[str] = frozenset(
    {
        "agent-comms",
        "bash",
        "docker",
        "gh",
        "git",
        "nra",
        "pytest",
        "python",
        "python3",
        "rsync",
        "sh",
        "ssh",
        "uv",
    }
)

# Compact tuple aliases stored inside the incremental pickle cache so warm
# loads deserialize in tens of milliseconds instead of constructing tens of
# thousands of per-site dataclass objects.
ImportEdgeTuple = tuple[str, tuple[str, ...], int, bool]
ClassMemberTuple = tuple[str, str, int, str, bool, bool]
MemberTypeTuple = tuple[str, str, str]
DataclassFieldTuple = tuple[str, str, str]
InstanceFieldTuple = tuple[str, str, int, str]
"""(attr_name, method_name, lineno, type_meaning) for `self.<attr>` writes in methods."""
DefaultFactoryTuple = tuple[str, int, str]
"""(field name, line of the `default_factory=` value, the factory as a dotted name, or ''
when it is a lambda or any other expression, whose calls the index records in the class
body)."""
ReferenceSiteTuple = tuple[str, int, str, str, str]
FieldAccessTuple = tuple[str, int, str, str, str, int, str, str]
ResolvedFieldAccessTuple = tuple[str, int, str, str, str, int, str]
CallSiteTuple = tuple[str, str, int, str, int, str]
ParamSignatureTuple = tuple[str, tuple[str, ...], int, int, tuple[str, ...]]
"""(function fqn, positional parameter names, positions an instance call binds, positions a
class call binds, unannotated parameter names): `self`/`cls` are bound implicitly, so a call's
first argument fills parameter 1 through an instance and parameter 0 or 1 through the class, by
the function's kind."""
CallArgTuple = tuple[str, str, str, str, int]
MemberBindingTuple = tuple[str, str, str]
"""(target_key, attr_name, value_key) for deferred attribute bindings (`self.x = param` or helper
`obj.x = val` where target/value types resolve via `inferred_param_types` or call-site pairing)."""
"""(callee owner key, callee member, argument slot, argument key). The owner key is `@C:fqn`
for a class named directly, `@F:fqn` for a module-level callable (member empty), otherwise the
receiver's `@T:fqn` or chain. The slot is the positional index or `kw=name`; the argument key is
`@T:fqn` or a receiver chain."""
SignatureTuple = tuple[str, tuple[str, ...], bool, str, str, str, str]
"""(function fqn, the parameter names a call may pass by keyword, whether `**kwargs` accepts any
other, the first parameter a call passes explicitly (after an implicit `self`/`cls`), that
parameter's annotation as written, the sibling method its whole body answers from on that
parameter or "", and how it falls back when it does). Recorded only for functions whose
decorators keep their signature."""
CallShapeTuple = tuple[str, str, tuple[str, ...], int, str, str]
"""(callee owner key, callee member, keyword names the call passes, line, calling scope, the
source text of its first positional argument), with the owner key as in `CallArgTuple`."""
ClassCallTuple = tuple[str, tuple[str, ...], int, bool, bool, int, str]
"""(callee owner key, keyword names, leading positional arg count, whether call unpacks `*`/`**`,
whether callee is a classmethod receiver like `cls(...)`, line, calling scope)."""
ConstructionTuple = tuple[str, str, int, str, str, bool, bool]
"""(constructed class fqn, constructing scope, line, the name the object is bound to, the method
called on it at its first later use in the block or "", whether that call passes a literal,
whether the object is handed on first instead: returned, passed or stored elsewhere, so the
obligation moves with it)."""
ReceiverConstructionTuple = tuple[str, int, str]
"""(calling scope, line, enclosing class fqn) of a classmethod calling its own class receiver
(`cls(...)`): it constructs that class or whichever subclass the call came through."""
SuperCallTuple = tuple[str, int, str, str]
"""(calling scope, line, enclosing class fqn, member) of `super().member(...)`: it runs the
next declaration of `member` after the enclosing class in the instance's MRO."""
FamilyRosterTuple = tuple[int, str, str, tuple[str, ...]]
FamilyKeySpecTuple = tuple[str, str, bool]
ArgvBuilderTuple = tuple[int, str, str, tuple[str, ...], tuple[str, ...], str]


def extract_cli_flags(text: str) -> tuple[str, ...]:
    """Extract unique sorted `--<flag>` tokens from CLI command text."""

    return tuple(sorted(set(_CLI_FLAG_RE.findall(text))))


def extract_cli_scripts(text: str) -> tuple[str, ...]:
    """Extract unique sorted `*.py` script paths or `-m <module>` tokens from CLI text."""

    found: list[str] = []
    seen: set[str] = set()
    for match in _CLI_SCRIPT_RE.findall(text):
        cleaned = " ".join(match.split())
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            found.append(cleaned)
    return tuple(found)


def has_cli_runner_token(text: str) -> bool:
    """Whether `text` contains a common CLI runner binary name as a standalone token."""

    for raw_tok in text.replace("&&", " ").replace(";", " ").split():
        base = raw_tok.strip("'\"").rsplit("/", 1)[-1]
        if base in _CLI_RUNNER_TOKENS:
            return True
    return False


def _is_receiver_param_name(name: str) -> bool:
    return name == "self" or name == "cls"


def is_public_concrete_callable(
    member_name: str,
    *,
    is_abs: bool,
    is_callable: bool,
) -> bool:
    """Whether a class member row is a public, concrete callable."""

    if not is_callable:
        return False
    if is_abs:
        return False
    return not member_name.startswith("_")


def _declared_words(stem: str) -> str:
    """Derive `DeclaredFamily` snake_case wire name from a class stem."""

    return _WORDS_BOUNDARY_RE.sub(
        r"\1_\2", _WORDS_ACRONYM_RE.sub(r"\1_\2", stem)
    ).lower()


def _looks_like_class_identifier(name: str) -> bool:
    stripped = name.lstrip("_")
    return bool(stripped) and stripped[0].isupper() and not stripped.isupper()


def _name_tokens(text: str) -> frozenset[str]:
    return frozenset(tok.lower() for tok in _TOKEN_SPLIT_RE.findall(text))


def _suggest_close_names(
    query: str,
    candidates: Iterable[str],
    *,
    limit: int = 8,
) -> tuple[str, ...]:
    """Rank suggestions, pruning impossible fuzzy matches before edit matching."""

    cleaned_query = query.strip()
    if not cleaned_query or limit <= 0:
        return ()
    q_low = cleaned_query.lower()
    q_tail = q_low.rsplit(".", 1)[-1]
    q_tokens = _name_tokens(cleaned_query)
    minimum_similarity = 0.55
    scored: list[tuple[int, float, int, str]] = []
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        c_low = cand.lower()
        c_tail = c_low.rsplit(".", 1)[-1]
        if c_low == q_low or c_tail == q_tail:
            scored.append((0, -1.0, len(cand), cand))
            continue
        c_tokens = _name_tokens(cand)
        overlap = len(q_tokens & c_tokens)
        token_coverage = overlap / max(len(q_tokens), 1) if q_tokens else 0.0
        token_jaccard = (
            overlap / max(len(q_tokens | c_tokens), 1)
            if (q_tokens and c_tokens)
            else 0.0
        )
        substring_match = len(q_tail) >= 3 and (
            q_tail in c_tail
            or (len(c_tail) >= max(6, len(q_tail) // 2) and c_tail in q_tail)
        )
        token_match = overlap >= 2 and token_coverage >= 0.5
        matchers = tuple(
            difflib.SequenceMatcher(None, left, right)
            for left, right in dict.fromkeys(((q_low, c_low), (q_tail, c_tail)))
        )
        # Both quick methods bound ratio from above. Lexically admitted names
        # still need their exact ratios for ranking, regardless of the bound.
        if not (substring_match or token_match) and not any(
            matcher.real_quick_ratio() >= minimum_similarity
            and matcher.quick_ratio() >= minimum_similarity
            for matcher in matchers
        ):
            continue
        ratio = max(matcher.ratio() for matcher in matchers)
        if substring_match:
            scored.append(
                (1, -(ratio + token_jaccard), abs(len(cand) - len(cleaned_query)), cand)
            )
        elif token_match or ratio >= minimum_similarity:
            scored.append(
                (
                    2,
                    -(token_coverage + token_jaccard + ratio),
                    abs(len(cand) - len(cleaned_query)),
                    cand,
                )
            )
    return tuple(item[3] for item in nsmallest(limit, scored))


def normalize_subtree_prefixes(subtrees: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for raw in subtrees:
        cleaned = raw.strip().replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        cleaned = cleaned.strip("/")
        if cleaned:
            normalized.append(cleaned)
    return tuple(dict.fromkeys(normalized))


def matches_subtrees(rel_path: str, subtrees: Sequence[str]) -> bool:
    if not subtrees:
        return True
    norm_rel = rel_path.replace("\\", "/")
    for sub in subtrees:
        if norm_rel == sub or norm_rel.startswith(f"{sub}/"):
            return True
    return False


@dataclass(frozen=True, slots=True)
class QueryDeclaration(FastSlottedState):
    """Shared static identity and lexical metadata for indexed declarations."""

    fqn: str
    owner_module: str
    local_qualname: str
    line_span: tuple[int, int]
    doc_summary: str
    decorator_names: tuple[str, ...]
    free_names: tuple[str, ...]

    @property
    def start_line(self) -> int:
        return self.line_span[0]

    @property
    def stop_line(self) -> int:
        return self.line_span[1]


@dataclass(frozen=True, slots=True)
class QueryClassRecord(QueryDeclaration):
    """Static class record indexed per module for fast C3 MRO and member lookup."""

    short_name: str
    raw_bases: tuple[str, ...]
    resolved_bases: tuple[str, ...]
    dataclass_flags: tuple[bool, bool, bool]
    is_nominal_family: bool
    is_abstract: bool
    members: tuple[ClassMemberTuple, ...]
    dataclass_fields: tuple[DataclassFieldTuple, ...]
    dataclass_init_enabled: bool = True
    dataclass_init_vars: tuple[str, ...] = ()
    dataclass_class_vars: tuple[str, ...] = ()
    family_key_spec: FamilyKeySpecTuple = ("", "", False)
    default_factories: tuple[DefaultFactoryTuple, ...] = ()
    """Each `field(default_factory=...)` its dataclass body declares."""
    enum_member_values: tuple[tuple[str, str], ...] = ()
    member_types: tuple[MemberTypeTuple, ...] = ()
    subclass_hook_computes: bool = False
    """Whether its `__init_subclass__` binds a name no source spells on each subclass
    (`setattr(cls, f"{prefix}_flag", ...)`), as `CreatedClassStore` reads it."""
    method_digests: tuple[tuple[str, str], ...] = ()
    instance_fields: tuple[InstanceFieldTuple, ...] = ()
    """(method name, digest of its decorators, parameters and body without its docstring):
    two methods with one digest are one implementation written twice."""

    def declarations_named(self, name: str) -> tuple[ClassMemberTuple, ...]:
        """Keep every same-name declaration, including overload signatures."""
        return tuple(member for member in self.members if member[0] == name)

    def member_named(self, name: str) -> ClassMemberTuple | None:
        """Methods use their final function declaration; annotations cannot replace a body."""
        declarations = self.declarations_named(name)
        if not declarations:
            return None
        return next((member for member in reversed(declarations) if member[5]), declarations[0])

    def member_signatures(self, name: str) -> tuple[str, ...]:
        return tuple(member[3] for member in self.declarations_named(name) if member[5])

    @property
    def is_dataclass_class(self) -> bool:
        return self.dataclass_flags[0]

    @property
    def is_frozen(self) -> bool:
        return self.dataclass_flags[1]

    @property
    def kw_only_default(self) -> bool:
        return self.dataclass_flags[2]


class LabelledKind(ABC):
    """A family whose members index records carry by `label`. Each family root adds
    `AutoRegisterMeta` and gets its own registry; a consumer asks `admits` for the kinds it
    wants (a kind may be a capability) instead of comparing labels."""

    __registry__: ClassVar[dict[str, type[LabelledKind]]]
    __registry_key__ = "label"
    __skip_if_no_key__ = True
    label: ClassVar[str]

    @classmethod
    def admits(cls, label: str, kinds: tuple[type[LabelledKind], ...]) -> bool:
        """Whether a record labelled `label` is one of `kinds`."""
        return issubclass(cls.__registry__[label], kinds)


class DeclKind(LabelledKind, metaclass=AutoRegisterMeta):
    """What a top-level declaration binds; symbol records carry the member's `label`."""


class CallableDecl(DeclKind):
    """A `def` or `async def`: something a call runs."""


class FunctionDecl(CallableDecl):
    label = "function"


class AsyncFunctionDecl(CallableDecl):
    label = "async_function"


class ClassDecl(DeclKind):
    label = "class"


class ValueDecl(DeclKind):
    """A name bound to a value rather than declared by `def` or `class`."""


class AssignmentDecl(ValueDecl):
    label = "assignment"


class TypeAliasDecl(ValueDecl):
    label = "type_alias"


@dataclass(frozen=True, slots=True)
class QuerySymbolRecord(QueryDeclaration):
    """Top-level declaration record indexed for `symbol` and `slice` queries."""

    decl_kind: str
    call_sig: str
    registered_owner: str
    source_start_line: int

    def declares(self, *kinds: type[LabelledKind]) -> bool:
        """Whether this declaration is one of `kinds` (a kind may be a capability)."""
        return DeclKind.admits(self.decl_kind, kinds)

    @classmethod
    def binding(
        cls,
        *,
        owner_module: str,
        name: str,
        line_span: tuple[int, int],
        free_names: tuple[str, ...],
        decl_kind: str,
        call_sig: str,
    ) -> QuerySymbolRecord:
        """Authoritative builder for top-level assignment and type-alias bindings."""

        return cls(
            fqn=f"{owner_module}.{name}",
            owner_module=owner_module,
            local_qualname=name,
            line_span=line_span,
            doc_summary="",
            decorator_names=(),
            free_names=free_names,
            decl_kind=decl_kind,
            call_sig=call_sig,
            registered_owner="",
            source_start_line=line_span[0],
        )


class AccessMode(LabelledKind, metaclass=AutoRegisterMeta):
    """How one recorded field access touches its member; access records carry its `label`."""


DeclareAccess = declare_member('DeclareAccess', (AccessMode,), label='declare')


class UseAccess(AccessMode):
    """An access in running code: what callers, readers and writers are counted from."""


class WriteAccess(UseAccess):
    label = "write"


class ReadAccess(UseAccess):
    label = "read"


@dataclass(frozen=True)
class ForeignValueAdapter(ForeignTypeRegistration, ABC, metaclass=AutoRegisterMeta):
    """Shared MRO-dispatched value adapter base; each family root declares `__registry_key__ = 'adapts'`."""

    value: object

    @classmethod
    def decode_with_fallback(
        cls,
        value: object,
        registry: Mapping[type, type[Self]],
        fallback: type[Self],
    ) -> Self:
        for foreign in type(value).__mro__:
            adapter_cls = registry.get(foreign)
            if adapter_cls is not None:
                return adapter_cls(value)
        return fallback(value)


@dataclass(frozen=True, slots=True)
class QueryModuleRecord(FastSlottedState):
    """Stat-validated core static summary of one Python source module."""

    import_name: str
    source_path: str
    mtime_ns: int
    byte_size: int
    import_edges: tuple[ImportEdgeTuple, ...]
    internal_imports: tuple[str, ...]
    all_internal_imports: tuple[str, ...]
    external_roots: tuple[str, ...]
    all_external_roots: tuple[str, ...]
    classes: tuple[QueryClassRecord, ...]
    symbols: tuple[QuerySymbolRecord, ...]
    type_aliases: tuple[str, ...] = ()
    marker_classes: tuple[str, ...] = ()
    rosters: tuple[FamilyRosterTuple, ...] = ()
    func_return_types: tuple[MemberTypeTuple, ...] = ()
    argv_builders: tuple[ArgvBuilderTuple, ...] = ()
    param_signatures: tuple[ParamSignatureTuple, ...] = ()
    call_args: tuple[CallArgTuple, ...] = ()
    member_bindings: tuple[MemberBindingTuple, ...] = ()
    signatures: tuple[SignatureTuple, ...] = ()
    call_shapes: tuple[CallShapeTuple, ...] = ()
    class_calls: tuple[ClassCallTuple, ...] = ()
    constructions: tuple[ConstructionTuple, ...] = ()
    receiver_constructions: tuple[ReceiverConstructionTuple, ...] = ()
    super_calls: tuple[SuperCallTuple, ...] = ()
    runtime_class_bases: tuple[str, ...] = ()
    """Each class the module names as a base of a class it creates at run time with
    `type(name, (base, ...), namespace)`, resolved like a class statement's bases."""
    docstrings: tuple[tuple[str, str], ...] = ()
    """(function or method fqn, first docstring line) for every function the module defines,
    nested and in classes included; top-level declarations also carry theirs on the symbol."""
    namespace_dests: tuple[str, ...] = ()
    """The `argparse.Namespace` attributes the module's `add_argument(...)` calls declare: a
    read `args.<dest>` is a declared attribute, not a member of some class."""
    top_import_bindings: tuple[tuple[str, str], ...] = ()
    """Sorted `(local_name, resolved_fqn)` pairs bound by top-level imports (including
    `if TYPE_CHECKING:` blocks) so symbol-level dependency graphs resolve aliases."""
    type_checking_imports: tuple[str, ...] = ()
    """Resolved module names imported inside top-level `if TYPE_CHECKING:` guards."""
    symbol_local_imports: tuple[tuple[str, str], ...] = ()
    """Sorted `(top_level_symbol_name, resolved_target)` pairs for local imports inside
    top-level class or function bodies."""

    @property
    def call_keyword_names(self) -> frozenset[str]:
        """Explicit keyword names in this module's original call-shape inventory."""
        return frozenset(
            keyword
            for _owner, _member, keywords, _line, _scope, _leading in self.call_shapes
            for keyword in keywords
        )

    def matches_stat(self, mtime_ns: int, byte_size: int) -> bool:
        if self.mtime_ns != mtime_ns:
            return False
        return self.byte_size == byte_size
