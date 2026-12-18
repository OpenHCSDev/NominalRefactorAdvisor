"""Rename a member of a class family: every declaration of it in the family, and every read
whose receiver is typed to the family.

The member is the one a class declares in its body: a method (any decorators), a property, a
field `name: T`, or a class attribute or enum member `NAME = value`. A constructor-owned
instance member instead starts at a receiver write proved by the existing binding authority.
Its family is the class and
every class below it; each of them that declares the member again is renamed with it, so
dispatch inside the family is unchanged. A read `receiver.member` is renamed when its receiver
is the family, by the class binding, the declarations or the type checker (the same typing
`move_method_to_class` uses); a read on another class is that class's own attribute and stays.

What the rename needs before it edits, each said with where it is read:

- a receiver the typing cannot place in the family or outside it;
- a new name some class in the family's MRO already binds, or a read of the new name that
  already reaches the family;
- a class outside the family that declares the member and that a family class inherits, so a
  receiver typed as it reaches the family's member by dispatch;
- a string naming the member (`getattr`, `hasattr`, `__dict__` keys, `__slots__`,
  `__match_args__`, an enum lookup by name) or a lookup by a name that is not a constant;
- for a dataclass field, the constructions: each one the scan proves has its keyword renamed,
  and a construction it cannot see (the class handed on as a value, `**` arguments, a class
  pattern by keyword, `asdict`/`fields` on the family) needs them shown;
- for a field of a stored record (`durable-bases`), the data migration its rows need.
"""

from __future__ import annotations

import ast
import importlib.util
import enum
from abc import ABC, abstractmethod
import keyword as keyword_module
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from time import monotonic
from functools import cached_property
from typing import ClassVar, TypeGuard

from nominal_refactor_advisor.type_checker_session import TYPES_EXTRA
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.foreign_family import NestedScope
from nominal_refactor_advisor.ast_projection import (
    CallKeywords,
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    BooleanPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import (
    AnsweredMethod,
    AnsweredUse,
    ClassBinding,
    FieldWalk,
    MethodReference,
    NamedFamilyMember,
    ReceiverBinding,
    TypedReceiver,
)
from nominal_refactor_advisor.read_sources import ModuleSource, ReadSource
from nominal_refactor_advisor.refactors.class_overlap import ClassReferenceSites
from nominal_refactor_advisor.stored_records import StoredRecords

_Declaration = ast.FunctionDef | ast.AsyncFunctionDef | ast.AnnAssign | ast.Assign
_CLASS_SCOPES = NestedScope.members
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


@dataclass(frozen=True)
class FieldPassingCall:
    """A proved construction of a family class: its keywords bind fields by name, its
    positional arguments bind them in declaration order."""

    source: ReadSource
    call: ast.Call
    where: str

    @cached_property
    def geometry(self) -> SourceTextGeometry:
        """The text of the parse the call was read in."""

        return SourceTextGeometry(self.source.parsed_module.source)

    @property
    def positional_fields(self) -> list[ast.expr]:
        """The positional arguments that bind fields."""

        return self.call.args


class FieldReplacingCall(FieldPassingCall):
    """`replace(instance, field=...)` on a family instance: its one positional argument is
    the instance, so only its keywords bind fields."""

    @property
    def positional_fields(self) -> list[ast.expr]:
        return self.call.args[1:]


@dataclass(frozen=True)
class FamilyMember(NamedFamilyMember, ABC):
    """A member declared in the body of a class, with the family that answers it: every
    family class that declares it again and, for a dataclass field, every proved call that
    passes it. A codemod over the member (rename, delete) says what it does with them."""

    FIELD_NAME_READERS: ClassVar[frozenset[str]] = frozenset({"asdict", "astuple", "fields"})
    """Calls that hand a dataclass's field names on as strings."""
    NAME_KEYED_BASES: ClassVar[frozenset[str]] = frozenset({"NamedTuple", "TypedDict"})
    """Bases whose members other code builds and reads by name."""

    @property
    @abstractmethod
    def where(self) -> str:
        """What the codemod does to the member, for its refusals."""

    @staticmethod
    def note_receiver_typing() -> None:
        """Say before the proofs run when receivers are typed only by their annotations."""

        if importlib.util.find_spec("mypy") is None:
            CodemodProgress.phase(
                f"mypy is not installed, so receivers are typed only by their annotations; {TYPES_EXTRA}"
            )

    @cached_property
    def index(self) -> CompactClassFamilyIndex:
        return self.snapshot.compact_class_index

    @cached_property
    def foreign_bases(self) -> tuple[tuple[str, str, str], ...]:
        """Each (class symbol, class, spelled base) in the lineage whose base the scan
        does not declare."""

        classes = self.index.classes_by_symbol
        return tuple(
            (symbol, classes[symbol].qualname, spelled)
            for symbol in sorted(self.lineage)
            if symbol in classes
            for spelled in classes[symbol].unresolved_base_names
        )

    def foreign_base_may_bind(self, symbol: str, spelled: str, name: str) -> bool:
        """Whether `spelled`, a base of `symbol` outside the scan, may bind `name`, read
        from its installed source through the declared MRO."""

        return self.snapshot.compact_class_index.unscanned_base_may_bind(symbol, spelled, name)

    def require_dispatch_inside_family(self) -> None:
        """No class outside the family declares the member where a family class inherits it."""

        refused: list[ValueError] = []
        classes = self.index.classes_by_symbol
        for symbol in sorted(self.lineage - self.family):
            if symbol in classes and self.member_name in classes[symbol].member_binding_names:
                refused.append(
                    NeedsInput(
                        f"{self.where} needs to start where dispatch starts: "
                        f"{classes[symbol].qualname!r} ({classes[symbol].file_path}:{classes[symbol].line}) "
                        f"also declares {self.member_name!r} and a family class inherits it; "
                        "start from that class, or show it is not the same member",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        for symbol, owner, spelled in self.foreign_bases:
            if self.foreign_base_may_bind(symbol, spelled, self.member_name):
                refused.append(
                    NeedsInput(
                        f"{self.where} needs to know `{spelled}` (a base of {owner!r} outside the scan) "
                        f"does not declare {self.member_name!r}; the family's member may override it",
                        NeededInput.PROOF,
                    )
                )
            if spelled.split("[", 1)[0].rsplit(".", 1)[-1] in self.NAME_KEYED_BASES:
                refused.append(
                    NeedsInput(
                        f"{self.where} needs every construction and key of `{spelled}` ({owner!r}); "
                        "its members are built and read by name",
                        NeededInput.PROOF,
                    )
                )
        NeedsInput.refuse_all(refused)

    @cached_property
    def is_enum(self) -> bool:
        """Whether the member is an enum member: its name is data (`.name`, `Enum["NAME"]`)."""

        if not isinstance(self.method, (ast.Assign, ast.AnnAssign)):
            return False
        for _symbol, _owner, spelled in self.foreign_bases:
            base = getattr(enum, spelled.split("[", 1)[0].rsplit(".", 1)[-1], None)
            if isinstance(base, type) and issubclass(base, enum.Enum):
                return True
        return False

    @cached_property
    def dataclass_classes(self) -> frozenset[str]:
        """The family classes whose own dataclass fields name the member."""

        compact = self.snapshot.compact_class_index.classes_by_symbol
        found = set()
        for symbol in self.family:
            indexed = compact.get(symbol)
            if indexed is None:
                continue
            names = indexed.own_dataclass_field_names
            if names is None:
                raise NeedsInput(f"{self.where} needs the dataclass fields of {indexed.qualname!r} placed", NeededInput.PROOF)
            if self.member_name in names:
                found.add(symbol)
        return frozenset(found)

    @property
    def _annotated_dataclass_field(self) -> ast.AnnAssign | None:
        return (
            self.method
            if isinstance(self.method, ast.AnnAssign) and self.dataclass_classes
            else None
        )

    def _skip_field_walk(self, walk: FieldWalk) -> bool:
        return walk.closed

    def require_field_constructions(self) -> None:
        """For a dataclass field: the rows that store it migrate first, every family class
        takes the generated `__init__`, and every construction the scan cannot rewrite is shown."""

        if self.is_enum and _enum_value_from_name(self.method):
            raise NeedsInput(
                f"{self.where} needs the member's value given: `auto()` derives it from the name",
                NeededInput.SOURCE_CHANGE,
            )
        field = self._annotated_dataclass_field
        if field is None:
            return
        refused: list[ValueError] = []
        if "InitVar" in ast.unparse(field.annotation):
            refused.append(
                NeedsInput(
                    f"{self.where} needs `__post_init__`'s parameter for the InitVar changed with it",
                    NeededInput.OPERATION,
                )
            )
        stored = sorted(self.family & frozenset(StoredRecords.of(self.snapshot, self.source_class.file_path).records))
        if stored:
            refused.append(
                NeedsInput(
                    f"{self.where} is a data migration: {', '.join(stored)} are stored records "
                    "(durable-bases) whose rows keep the field's name",
                    NeededInput.OPERATION,
                )
            )
        classes = self.index.classes_by_symbol
        for symbol in sorted(self.family):
            if symbol in classes and classes[symbol].member_binding_names & {"__init__", "__new__"}:
                refused.append(
                    NeedsInput(
                        f"{self.where} needs `{classes[symbol].qualname}.__init__`'s parameters: it declares "
                        "its own constructor, so its keywords are not the field",
                        NeededInput.PROOF,
                    )
                )
        NeedsInput.refuse_all(refused)

    @cached_property
    def field_calls(self) -> tuple[FieldPassingCall, ...]:
        """Each proved call that binds a family class's fields: a construction, or a
        `replace` of a family instance. Refuses once, naming every call it cannot prove."""

        if self._annotated_dataclass_field is None:
            return ()
        found: list[FieldPassingCall] = []
        refused: list[ValueError] = []
        for site in ClassReferenceSites(self.snapshot, self.family).sites:
            if site.role.binds_fields:
                match site.parent:
                    case ast.Call() as call:
                        found.append(FieldPassingCall(site.source, call, site.location))
                    case ast.MatchClass(kwd_attrs=names) if self.member_name in names:
                        refused.append(NeedsInput(
                            f"{self.where} needs the class pattern at {site.location} rewritten by hand",
                            NeededInput.OPERATION,
                        ))
            elif not (site.role.distinguishes_identity or site.is_annotation or site.is_base):
                refused.append(NeedsInput(
                    f"{self.where} needs the constructions behind {site.location}, which passes "
                    f"`{ast.unparse(site.node)}` on as a value",
                    NeededInput.PROOF,
                ))
        receivers: list[TypedReceiver] = []
        replaced: dict[ast.Call, ReadSource] = {}
        copied: list[str] = []
        reachable_paths = self._family_reachable_file_paths
        declaring_paths = frozenset(file_path for file_path, _body in self.declaring_bodies)
        reader_tokens = ("replace", *self.FIELD_NAME_READERS)
        candidate_modules = tuple(
            parsed
            for parsed in self.snapshot.parsed_modules
            if (reachable_paths is None or parsed.file_path in reachable_paths)
            and (
                parsed.file_path in declaring_paths
                or any(token in parsed.source for token in reader_tokens)
            )
        )
        last_progress = monotonic()
        for mod_idx, parsed in enumerate(candidate_modules, start=1):
            now = monotonic()
            if now - last_progress >= 1.0:
                CodemodProgress.phase(
                    f"proving dataclass field readers for {self.member_name!r}: "
                    f"scanning {mod_idx}/{len(candidate_modules)} ({parsed.file_path})"
                )
                last_progress = now
            index = parsed.fact(ModuleNodeIndex)
            replaces = _DataclassReplace(parsed)
            for call in index.calls:
                where = f"{parsed.file_path}:{call.lineno}"
                callee = _callee(call.func)
                walk = FieldWalk.of(call, index.parents)
                if walk is not None and self._skip_field_walk(walk):
                    continue
                if replaces.calls(call):
                    if self.replace_names_member(call):
                        receivers.append(TypedReceiver(parsed, call.args[0], call, where, None))
                        replaced[call] = ModuleSource(parsed)
                    else:
                        copied.append(where)
                elif replaces.reads_fields(call, self.FIELD_NAME_READERS):
                    receivers.append(TypedReceiver(parsed, call.args[0], call, where, None))
                elif _constructs_own_class(call, parsed, index.parents, self):
                    found.append(FieldPassingCall(ModuleSource(parsed), call, where))
        self.note_copying_replaces(copied)
        if receivers:
            CodemodProgress.phase(
                f"proving dataclass field readers for {self.member_name!r}: "
                f"typing {len(receivers)} reader/replace receiver(s)"
            )
        try:
            reached = self.reaching(receivers)
        except ValueError as error:
            refused.append(NeedsInput(f"{self.where} needs {error}", NeededInput.SOURCE_CHANGE))
            reached = []
        for receiver, _binding in reached:
            call = receiver.anchor
            assert isinstance(call, ast.Call)
            if call not in replaced:
                refused.append(NeedsInput(
                    f"{self.where} needs {receiver.where} shown: it reads the field names as strings",
                    NeededInput.PROOF,
                ))
                continue
            found.append(FieldReplacingCall(replaced[call], call, receiver.where))
        NeedsInput.refuse_all(refused)
        return tuple(found)

    def replace_names_member(self, call: ast.Call) -> bool:
        """Whether `replace(x, ...)` may pass the member: a keyword spelling it, or a `**`
        splat that could. Any other `replace` copies every field it is not given by the
        field's current name, so it follows the member's change by construction."""

        return any(keyword.arg == self.member_name for keyword in call.keywords) or bool(
            CallKeywords.of(call.keywords).splats
        )

    def note_copying_replaces(self, copied: Sequence[str]) -> None:
        """List the `dataclasses.replace` calls, in modules that can hold the family, that
        pass no keyword for the member: whatever their receiver, they copy it by name."""

        reachable = self._family_reachable_file_paths
        shown = [where for where in copied if reachable is None or where.rsplit(":", 1)[0] in reachable]
        if shown:
            CodemodProgress.phase(
                f"not blocking (replace copies by current name) ({len(shown)}): "
                + ", ".join(shown[:12])
                + (f" and {len(shown) - 12} more" if len(shown) > 12 else "")
            )

    @cached_property
    def field_keywords(self) -> tuple[tuple[ReadSource, ast.keyword], ...]:
        """Each `field=` keyword a proved call of a family class passes."""

        return tuple(
            (passing.source, keyword)
            for passing in self.field_calls
            for keyword in self.passed(passing.call, passing.where)
        )

    def passed(self, call: ast.Call, where: str) -> Iterator[ast.keyword]:
        """The keywords of `call` that pass the member; a `**` splat could pass it unseen."""

        if CallKeywords.of(call.keywords).splats:
            raise NeedsInput(f"{self.where} needs the keywords {where} unpacks with `**`", NeededInput.PROOF)
        return (keyword for keyword in call.keywords if keyword.arg == self.member_name)

    @cached_property
    def family_bodies(self) -> tuple[tuple[str, ast.ClassDef], ...]:
        """Each family class's body, with the file that declares it."""

        classes = self.index.classes_by_symbol
        return tuple(
            (
                classes[symbol].file_path,
                ResolvedClassTarget.from_rewrite_target(
                    self.snapshot,
                    SourceRewriteTarget.for_symbol(classes[symbol].file_path, classes[symbol].qualname),
                ).node,
            )
            for symbol in sorted(self.family)
            if symbol in classes
        )

    @cached_property
    def declaring_bodies(self) -> tuple[tuple[str, ast.ClassDef], ...]:
        """The family class bodies that declare the member: the target and each class that declares it again."""

        return tuple(
            (file_path, body) for file_path, body in self.family_bodies
            if any(declared_name(statement) == self.member_name for statement in body.body)
            or self.member_name in {
                node.id for node in class_scope_nodes(body)
                if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)
            }
        )


@dataclass(frozen=True)
class RenamedMember(FamilyMember):
    """A member of a class family, renamed together with every read the family answers."""

    new_name: str
    shadow_only: bool = False

    @classmethod
    def require(
        cls,
        snapshot: CodemodSourceSnapshot,
        target: SourceRewriteTarget,
        member_name: str,
        new_name: str,
        *,
        shadow_only: bool = False,
    ) -> RenamedMember:
        cls.note_receiver_typing()
        source_class = ResolvedClassTarget.from_rewrite_target(snapshot, target)
        if not new_name.isidentifier() or keyword_module.iskeyword(new_name):
            raise NeedsInput(f"renaming needs a Python identifier for the new name, not {new_name!r}", NeededInput.SOURCE_CHANGE)
        if new_name == member_name:
            raise NeedsInput(f"renaming needs a new name other than {member_name!r}", NeededInput.SOURCE_CHANGE)
        for name in (member_name, new_name):
            if name.startswith("__"):
                raise NeedsInput(
                    f"renaming needs a name the runtime does not read by spelling; {name!r} is a dunder "
                    "or a private name Python mangles per class",
                    NeededInput.PROOF,
                )
        declaration = next(
            (
                statement for statement in source_class.node.body
                if declared_name(statement) == member_name
            ),
            None,
        )
        renamed: RenamedMember
        if declaration is None:
            renamed = RenamedInstanceAttribute.from_constructor(
                snapshot, source_class, member_name, new_name, shadow_only=shadow_only
            )
        else:
            renamed = cls(snapshot, source_class, declaration, member_name, new_name, shadow_only=shadow_only)
        if (field_declaration := renamed._annotated_dataclass_field) is not None:
            renamed = RenamedDataclassField(
                snapshot, source_class, field_declaration, member_name, new_name, shadow_only=shadow_only
            )
        CodemodProgress.phase(f"proving every lookup of {member_name!r} stays inside its family")
        NeedsInput.every(
            renamed.require_dispatch_inside_family,
            renamed.require_free_new_name,
            renamed.require_no_name_strings,
            renamed.require_field_constructions,
            lambda: renamed.field_keywords,
        )
        return renamed

    @property
    def where(self) -> str:
        return f"renaming `{self.symbol}.{self.member_name}` to {self.new_name!r}"

    _PROPERTY_DECORATOR_NAMES: ClassVar[frozenset[str]] = frozenset({"property", "cached_property"})

    def _is_function_declaration(self) -> bool:
        return ast.unparse(self.method).lstrip().startswith(("def ", "async def ", "@"))

    def _is_property_declaration(self) -> bool:
        for line in ast.unparse(self.method).splitlines():
            stripped = line.strip()
            if not stripped.startswith("@"):
                break
            dec_name = stripped[1:].split("(", 1)[0].rsplit(".", 1)[-1]
            if dec_name in self._PROPERTY_DECORATOR_NAMES:
                return True
        return False

    def _ancestor_keeps_shadowed_member(self, symbol: str) -> bool:
        if not self.shadow_only or symbol in self.family:
            return False
        classes = self.index.classes_by_symbol
        if symbol in self.lineage and symbol in classes:
            return self.member_name in classes[symbol].member_binding_names
        foreign_ancestors, _opaque = self._foreign_ancestors
        if symbol in foreign_ancestors:
            target_tail = symbol.rsplit(".", 1)[-1]
            return any(
                self.foreign_base_may_bind(owner_sym, spelled, self.member_name)
                for owner_sym, _owner, spelled in self.foreign_bases
                if spelled.split("[", 1)[0].rsplit(".", 1)[-1] == target_tail
            )
        return False

    def require_dispatch_inside_family(self) -> None:
        if not self.shadow_only:
            super().require_dispatch_inside_family()
            return
        if self._is_function_declaration() and not self._is_property_declaration():
            raise NeedsInput(
                f"{self.where} with --shadow-only applies to non-method shadowing members "
                "(fields, class attributes, or properties), not method overrides",
                NeededInput.SOURCE_CHANGE,
            )
        refused: list[ValueError] = []
        for _symbol, owner, spelled in self.foreign_bases:
            if spelled.split("[", 1)[0].rsplit(".", 1)[-1] in self.NAME_KEYED_BASES:
                refused.append(
                    NeedsInput(
                        f"{self.where} needs every construction and key of `{spelled}` ({owner!r}); "
                        "its members are built and read by name",
                        NeededInput.PROOF,
                    )
                )
        NeedsInput.refuse_all(refused)

    def require_free_new_name(self) -> None:
        """No class in the family's MRO binds the new name, and no read of it reaches the family."""

        CodemodProgress.phase(f"proving {self.new_name!r} is free across the family and its callers")
        refused: list[ValueError] = []
        classes = self.index.classes_by_symbol
        for symbol in sorted(self.lineage):
            if symbol in classes and self.new_name in classes[symbol].member_binding_names:
                refused.append(
                    NeedsInput(
                        f"{self.where} needs another name: {classes[symbol].qualname!r} "
                        f"({classes[symbol].file_path}:{classes[symbol].line}) already binds {self.new_name!r}",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
        for symbol, owner, spelled in self.foreign_bases:
            if self.foreign_base_may_bind(symbol, spelled, self.new_name):
                refused.append(
                    NeedsInput(
                        f"{self.where} needs another name, or proof that `{spelled}` (a base of {owner!r} "
                        f"outside the scan) does not declare {self.new_name!r}",
                        NeededInput.PROOF,
                    )
                )
        for _file_path, body in self.declaring_bodies:
            for node in class_scope_nodes(body):
                if isinstance(node, ast.Name) and node.id == self.new_name:
                    refused.append(
                        NeedsInput(
                            f"{self.where} needs another name: the body of {body.name!r} reads "
                            f"{self.new_name!r} at line {node.lineno}, which the renamed member would bind",
                            NeededInput.SOURCE_CHANGE,
                        )
                    )
        NeedsInput.refuse_all(refused)
        probe = replace(self, member_name=self.new_name)
        try:
            reached = probe.reaching(probe.references())
        except NeedsInput:
            raise
        except ValueError as error:
            raise NeedsInput(f"{self.where} needs another name: {error}", NeededInput.SOURCE_CHANGE) from error
        if reached:
            raise NeedsInput(
                f"{self.where} needs another name: {reached[0][0].where} already reads "
                f"{self.new_name!r} on the family",
                NeededInput.SOURCE_CHANGE,
            )

    def require_no_name_strings(self) -> None:
        """No string spells the member where it reaches the family: a constant in a family
        class body (`__slots__`, `__match_args__`), a namespace key, an enum name; and no
        lookup by a name that is not a constant runs on the family. Refuses once, naming
        every site."""

        CodemodProgress.phase(f"proving no string or reflective lookup spells {self.member_name!r}")
        refused: list[ValueError] = []
        for _file_path, body in self.family_bodies:
            refused.extend(
                NeedsInput(
                    f"{self.where} needs the string {self.member_name!r} in the body of "
                    f"{body.name!r} (line {node.lineno}) shown to be no read of the member",
                    NeededInput.SOURCE_CHANGE,
                )
                for node in ast.walk(body)
                if isinstance(node, ast.Constant) and node.value == self.member_name
            )
        for parsed in self.snapshot.parsed_modules:
            if repr(self.member_name)[1:-1] not in parsed.source:
                continue
            for node in ast.walk(parsed.module):
                if not (isinstance(node, ast.Constant) and node.value == self.member_name):
                    continue
                if self.is_enum or namespace_object(node, parsed.fact(ModuleNodeIndex).parents) is not None:
                    refused.append(NeedsInput(
                        f"{self.where} needs {parsed.file_path}:{node.lineno} shown not to read the "
                        f"member by its name {self.member_name!r}",
                        NeededInput.SOURCE_CHANGE,
                    ))
        lookups = self.lookups_reaching_family()
        if lookups:
            refused.append(NeedsInput(
                f"{self.where} needs each lookup shown not to look the member up by name: {'; '.join(lookups)}",
                NeededInput.PROOF,
            ))
        NeedsInput.refuse_all(refused)

    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        return AnsweredUse(site.file_path, site.attribute)

    def answered_uses(
        self, reached: Sequence[tuple[TypedReceiver, ReceiverBinding]],
        *, additional: Sequence[AnsweredUse] = (),
    ) -> tuple[AnsweredUse, ...]:
        """A rename edits only the attribute's name, so one read nested in another is fine."""

        return (
            *(self.answer(receiver.site, binding) for receiver, binding in reached if receiver.site),
            *additional,
        )

    def annotation_replacements(
        self, annotation_source: str,
    ) -> dict[str, list[SourceTextSpanReplacement]]:
        return _field_annotation_replacements(
            self.snapshot, self.declaring_bodies, self.member_name, annotation_source
        )

    def replacements(self) -> dict[str, list[SourceTextSpanReplacement]]:
        """Every span the rename rewrites, by file."""

        geometries: dict[str, SourceTextGeometry] = {}

        def geometry(file_path: str) -> SourceTextGeometry:
            if file_path not in geometries:
                geometries[file_path] = SourceTextGeometry(self.snapshot.sources_by_file_path[file_path])
            return geometries[file_path]

        spans: dict[str, set[tuple[int, int]]] = {}

        def renamed(file_path: str, start: int, length: int) -> None:
            spans.setdefault(file_path, set()).add((start, start + length))

        try:
            uses = self.answering_calls()
        except ValueError as error:
            raise NeedsInput(f"{self.where} needs {error}", NeededInput.SOURCE_CHANGE) from error
        for use in uses:
            end = geometry(use.file_path).required_node_offsets(use.attribute)[1]
            renamed(use.file_path, end - len(self.member_name), len(self.member_name))
        for file_path, body in self.declaring_bodies:
            for start in _declaration_offsets(geometry(file_path), body, self.member_name):
                renamed(file_path, start, len(self.member_name))
        for source, keyword in self.field_keywords:
            renamed(source.file_path, source.node_offsets(keyword)[0], len(self.member_name))
        return {
            file_path: [
                SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=self.new_name)
                for start, end in sorted(found)
            ]
            for file_path, found in spans.items()
        }


@dataclass(frozen=True)
class RenamedInstanceAttribute(RenamedMember):
    """An instance member introduced by a proved constructor receiver write.

    Writes and reads use the same receiver-binding proof as other member renames;
    a constructor write is not a class attribute or a generated dataclass keyword.
    """

    INSTANCE_LAYOUT_MEMBERS: ClassVar[frozenset[str]] = frozenset({
        "__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__slots__",
        "__init_subclass__",
    })

    @classmethod
    def from_constructor(
        cls,
        snapshot: CodemodSourceSnapshot,
        source_class: ResolvedClassTarget,
        member_name: str,
        new_name: str,
        *,
        shadow_only: bool = False,
    ) -> RenamedInstanceAttribute:
        constructors = tuple(
            statement for statement in source_class.node.body
            if isinstance(statement, ast.FunctionDef) and statement.name == "__init__"
        )
        if len(constructors) != 1 or constructors[0].decorator_list:
            raise NeedsInput(
                f"renaming {source_class.qualname}.{member_name} needs one undecorated "
                "constructor introducing the instance member",
                NeededInput.PROOF,
            )
        constructor = constructors[0]
        parameters = (*constructor.args.posonlyargs, *constructor.args.args)
        if not parameters:
            raise NeedsInput("an instance constructor needs its receiver parameter", NeededInput.PROOF)
        parsed = snapshot.parsed_module_for_source_path(source_class.file_path)
        index = parsed.fact(ModuleNodeIndex)
        for attribute in index.attributes_by_attr.get(member_name, ()):
            if not (
                isinstance(attribute.ctx, ast.Store)
                and isinstance(attribute.value, ast.Name)
                and attribute.value.id == parameters[0].arg
                and index.scope_of(attribute) is constructor
            ):
                continue
            declaration = index.parents.get(attribute)
            if not isinstance(declaration, (ast.Assign, ast.AnnAssign)):
                raise NeedsInput(
                    f"{source_class.file_path}:{attribute.lineno} needs a direct constructor assignment",
                    NeededInput.PROOF,
                )
            renamed = cls(snapshot, source_class, declaration, member_name, new_name, shadow_only=shadow_only)
            receiver = TypedReceiver(
                parsed, attribute.value, attribute,
                f"{source_class.file_path}:{attribute.lineno}",
                MethodReference(source_class.file_path, attribute),
            )
            if renamed.reaching((receiver,)):
                return renamed
        raise NeedsInput(
            f"renaming needs {member_name!r} declared by {source_class.qualname!r} "
            "in its class body or on its proved constructor receiver",
            NeededInput.SOURCE_CHANGE,
        )

    @cached_property
    def is_enum(self) -> bool:
        return False

    @property
    def _annotated_dataclass_field(self) -> None:
        return None

    def annotation_replacements(
        self, annotation_source: str,
    ) -> dict[str, list[SourceTextSpanReplacement]]:
        raise NeedsInput(
            f"{self.where} needs constructor annotation migration to {annotation_source!r}; "
            "class-body annotation replacement does not retype instance assignments",
            NeededInput.OPERATION,
        )

    def answer(self, site: MethodReference, binding: ReceiverBinding) -> AnsweredUse:
        binding.require_instance_member(f"{site.file_path}:{site.attribute.lineno}")
        return super().answer(site, binding)

    def require_dispatch_inside_family(self) -> None:
        super().require_dispatch_inside_family()
        classes = self.index.classes_by_symbol
        for symbol in sorted(self.lineage):
            if symbol not in classes:
                continue
            target = ResolvedClassTarget.from_rewrite_target(
                self.snapshot,
                SourceRewriteTarget.for_symbol(classes[symbol].file_path, classes[symbol].qualname),
            )
            if target.node.decorator_list or target.node.keywords:
                raise NeedsInput(
                    f"{self.where} needs the class-creation effects at {symbol} proved "
                    "before treating its constructor writes as ordinary instance storage",
                    NeededInput.PROOF,
                )
            if not (self.shadow_only and symbol not in self.family) and self.member_name in classes[symbol].member_binding_names:
                raise NeedsInput(
                    f"{self.where} needs the class-body redeclaration at {symbol} proved "
                    "together with its constructor writes; descriptor and generated-field "
                    "behavior is not an instance-only rename",
                    NeededInput.PROOF,
                )
            hooks = classes[symbol].member_binding_names & self.INSTANCE_LAYOUT_MEMBERS
            if hooks:
                raise NeedsInput(
                    f"{self.where} needs the instance attribute behavior of "
                    f"{symbol}: {', '.join(sorted(hooks))}",
                    NeededInput.PROOF,
                )
        foreign, opaque = self._foreign_ancestors
        if foreign or opaque:
            raise NeedsInput(
                f"{self.where} needs native instance layout and attribute behavior "
                f"of its non-scanned bases: {', '.join(sorted(foreign)) or 'unresolved bases'}",
                NeededInput.PROOF,
            )


@dataclass(frozen=True)
class RenamedDataclassField(RenamedMember):
    """A renamed dataclass field. Renaming it renames what `getattr(x, f.name)` over
    `fields(x)` reads, so that lookup follows by construction and can never break; what
    the walk hands on (a key, a serialized form) changes, so each one is listed."""

    def collect_enumerated_lookup(self, receiver: TypedReceiver, unbounded: list[TypedReceiver]) -> None:
        del receiver, unbounded

    def _skip_field_walk(self, walk: FieldWalk) -> bool:
        del walk
        return True

    def followed_field_enumerations(self) -> tuple[str, ...]:
        """Where a lookup reads the member by whatever it is named now, so this change moves
        what it reads with no edit; what it hands on (a key, a serialized form) changes."""

        followed: list[str] = []
        for sites in self._reachable_lookup_sites():
            for site in sites.receivers:
                site.names.collect_followed_enumeration(self, site.receiver.where, followed)
        return tuple(followed)

    def require_no_name_strings(self) -> None:
        super().require_no_name_strings()
        followed = self.followed_field_enumerations()
        if followed:
            CodemodProgress.phase(
                f"enumerates fields by current name, will see {self.new_name!r} "
                f"(not blocking, {len(followed)}): {', '.join(followed)}"
            )


def declared_name(statement: ast.stmt) -> str | None:
    match statement:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
            return name
        case ast.AnnAssign(target=ast.Name(id=name)):
            return name
        case ast.Assign(targets=[ast.Name(id=name)]):
            return name
    return None


def declares(statement: ast.stmt, name: str) -> TypeGuard[_Declaration]:
    """Whether a class-body statement declares the member `name`."""

    return declared_name(statement) == name


def class_scope_nodes(body: ast.ClassDef) -> Iterator[ast.AST]:
    """The nodes evaluated in the class's own scope: its statements, and of a nested def or
    class only the decorators, defaults and bases; not function bodies or comprehensions."""

    pending: list[ast.AST] = list(body.body)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(node.decorator_list)
            pending.extend(node.args.defaults)
            pending.extend(default for default in node.args.kw_defaults if default is not None)
        elif isinstance(node, ast.ClassDef):
            pending.extend((*node.decorator_list, *node.bases, *node.keywords))
        elif isinstance(node, (ast.Lambda, *_COMPREHENSIONS)):
            continue
        else:
            pending.extend(ast.iter_child_nodes(node))


def _declaration_offsets(geometry: SourceTextGeometry, body: ast.ClassDef, name: str) -> Iterator[int]:
    """Where the class body spells the member's name: each def or class of it, and each name
    the class scope binds or reads after it first binds it."""

    nodes = list(class_scope_nodes(body))
    bound_at = min(
        (
            node.lineno for node in nodes
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name)
            or (isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load))
        ),
        default=None,
    )
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            start = geometry.required_node_offsets(node)[0]
            for decorator in node.decorator_list:
                start = max(start, geometry.required_node_offsets(decorator)[1])
            keyword = "class" if isinstance(node, ast.ClassDef) else "def"
            yield geometry.source.index(name, geometry.source.index(keyword, start) + len(keyword))
        elif isinstance(node, ast.Name) and node.id == name:
            if isinstance(node.ctx, ast.Load) and (bound_at is None or node.lineno < bound_at):
                continue
            yield geometry.required_node_offsets(node)[0]


@dataclass(frozen=True)
class _DataclassReplace:
    """The calls in one module that its imports resolve to `dataclasses.replace`
    (`from dataclasses import replace`, `dataclasses.replace`, an alias of either); a
    `replace` bound to anything else (`str.replace`, a store's) is not one."""

    parsed: ParsedModule

    @cached_property
    def bindings(self) -> ModuleNominalBindingAuthority:
        return ModuleNominalBindingAuthority(self.parsed)

    def calls(self, call: ast.Call) -> bool:
        """Whether `call` is `dataclasses.replace(x, ...)`."""

        chain = ExpressionReference.decoded(call.func).attribute_chain or ()
        return (
            bool(chain)
            and bool(call.args)
            and "dataclasses" in self.parsed.source
            and self.bindings.snapshot_before(call.lineno).reference_for(chain).has_bound_name("dataclasses.replace")
        )

    def reads_fields(self, call: ast.Call, names: frozenset[str]) -> bool:
        """Whether `call` resolves to `dataclasses.{asdict,astuple,fields}` (or a star-import)."""

        if not call.args:
            return False
        chain = ExpressionReference.decoded(call.func).attribute_chain or ()
        if not chain or chain[-1] not in names:
            return False
        if self.parsed.has_star_import:
            return True
        if "dataclasses" not in self.parsed.source:
            return False
        reference = self.bindings.snapshot_before(call.lineno).reference_for(chain)
        return any(reference.has_bound_name(f"dataclasses.{name}") for name in names)


def _callee(func: ast.expr) -> str | None:
    match func:
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _enum_value_from_name(declaration: _Declaration) -> bool:
    value = declaration.value if isinstance(declaration, (ast.Assign, ast.AnnAssign)) else None
    return isinstance(value, ast.Call) and _callee(value.func) == "auto"


def namespace_object(node: ast.Constant, parents: Mapping[ast.AST, ast.AST]) -> ast.expr | None:
    """The object whose namespace a constant is a key read from (`x` in `x.__dict__["k"]`
    and `vars(x).get("k")`), or None when the constant is no such key."""

    parent = parents.get(node)
    match parent:
        case ast.Subscript(value=owner, slice=key) if key is node:
            pass
        case ast.Call(func=ast.Attribute(value=owner, attr="get"), args=[key, *_]) if key is node:
            pass
        case _:
            return None
    match owner:
        case ast.Attribute(value=namespace, attr="__dict__") | ast.Call(func=ast.Name(id="vars"), args=[namespace]):
            return namespace
    return None


def _constructs_own_class(
    call: ast.Call, parsed: ParsedModule, parents: dict[ast.AST, ast.AST], renamed: FamilyMember,
) -> bool:
    """A construction spelled through the class it runs in, inside a family class: `cls(...)`,
    `type(self)(...)`, `self.__class__(...)`, or the `__init__` reached by `super()`."""

    match call.func:
        case ast.Name(id="cls"):
            pass
        case ast.Call(func=ast.Name(id="type"), args=[ast.Name(id="self")]):
            pass
        case ast.Attribute(value=ast.Name(id="self"), attr="__class__"):
            pass
        case ast.Attribute(value=ast.Call(func=ast.Name(id="super")), attr="__init__"):
            pass
        case _:
            return False
    current = parents.get(call)
    names: list[str] = []
    while current is not None:
        if isinstance(current, ast.ClassDef):
            names.append(current.name)
        current = parents.get(current)
    qualname = ".".join(reversed(names))
    return (parsed.file_path, qualname) in renamed.family_declarations


@dataclass(frozen=True, kw_only=True)
class AnnotatedRenamePayloadMixin:
    """Optional type-annotation update and companion import shared by rename operations."""

    new_annotation: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )
    add_import: str | None = codemod_payload_field(
        OptionalStringPayloadValueCodec(), default=None
    )

    def validated_annotation(self) -> str | None:
        if self.new_annotation is None:
            return None
        stripped = self.new_annotation.strip()
        if not stripped:
            raise NeedsInput(
                "new_annotation must be a non-empty Python type expression",
                NeededInput.SOURCE_CHANGE,
            )
        try:
            ast.parse(stripped, mode="eval")
        except SyntaxError as error:
            raise NeedsInput(
                f"new_annotation {stripped!r} is not valid Python: {error}",
                NeededInput.SOURCE_CHANGE,
            ) from error
        return stripped

    def import_mutations(
        self,
        file_paths: Iterable[str],
        *,
        rationale: str,
    ) -> tuple[ModuleImportMutation, ...]:
        if self.add_import is None:
            return ()
        return tuple(
            ModuleImportMutation.from_source(
                file_path=file_path,
                import_source=self.add_import,
                rationale=rationale,
            )
            for file_path in sorted(dict.fromkeys(file_paths))
        )


class _AnnAssignFieldProbe(ShallowAstNodeProbe):
    """Extracts an annotated attribute declaration matching `member_name`."""

    def __init__(self, member_name: str) -> None:
        self.member_name = member_name
        self.matches: list[ast.AnnAssign] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if ExpressionReference.decoded(node.target).identifier == self.member_name:
            self.matches.append(node)


def _find_annotated_member_in_body(
    body: ast.ClassDef,
    member_name: str,
) -> ast.AnnAssign | None:
    probe = _AnnAssignFieldProbe(member_name)
    for stmt in body.body:
        probe.visit(stmt)
    return next(iter(probe.matches), None)


def _field_annotation_replacements(
    snapshot: CodemodSourceSnapshot,
    bodies: Sequence[tuple[str, ast.ClassDef]],
    member_name: str,
    annotation_source: str,
) -> dict[str, list[SourceTextSpanReplacement]]:
    by_file: dict[str, list[SourceTextSpanReplacement]] = {}
    geometries: dict[str, SourceTextGeometry] = {}
    for file_path, body in bodies:
        ann_stmt = _find_annotated_member_in_body(body, member_name)
        if ann_stmt is None:
            continue
        geometry = geometries.get(file_path)
        if geometry is None:
            geometry = SourceTextGeometry(snapshot.sources_by_file_path[file_path])
            geometries[file_path] = geometry
        start, end = geometry.required_node_offsets(ann_stmt.annotation)
        by_file.setdefault(file_path, []).append(
            SourceTextSpanReplacement.from_offsets(
                start_offset=start,
                end_offset=end,
                replacement_source=annotation_source,
            )
        )
    return by_file


@dataclass(frozen=True, kw_only=True)
class RenameClassMemberOperation(
    AnnotatedRenamePayloadMixin, RepositorySourceReprovedOperation
):
    """Rename `member_name` of the target class to `new_name`: its class-body or constructor declaration and
    every family class that declares it again, every read whose receiver the class binding,
    the declarations or the type checker types to the family, `super()` reads from the
    family, and, for a dataclass field, the keyword of every proved construction. Optionally
    updates annotated field declarations with `new_annotation` and adds `add_import`."""

    member_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    new_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    shadow_only: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=False)

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        if self.target.qualname is None:
            raise NeedsInput(f"{self.operation_key()} needs the class as target_qualname", NeededInput.SOURCE_CHANGE)
        annotation_source = self.validated_annotation()
        target = SourceRewriteTarget(file_path=source_path, qualname=self.target.qualname)
        if self.new_name == self.member_name and annotation_source is not None:
            source_class = ResolvedClassTarget.from_rewrite_target(snapshot, target)
            ann_decl = _find_annotated_member_in_body(source_class.node, self.member_name)
            if ann_decl is None:
                raise NeedsInput(
                    f"{source_class.qualname}.{self.member_name} has no annotated declaration to retype",
                    NeededInput.SOURCE_CHANGE,
                )
            retyped = RenamedMember(snapshot, source_class, ann_decl, self.member_name, self.new_name)
            annotation_replacements = _field_annotation_replacements(
                snapshot, retyped.declaring_bodies, self.member_name, annotation_source
            )
            rationale = (
                self.rationale
                or f"Retype {retyped.symbol}.{self.member_name} to {annotation_source!r}."
            )
            edits: list[NominalSourceEdit] = []
            for file_path, file_replacements in sorted(annotation_replacements.items()):
                edits.extend(
                    SourceTextGeometry(snapshot.sources_by_file_path[file_path]).physical_edits(
                        file_path=file_path,
                        replacements=file_replacements,
                        rationale=rationale,
                    )
                )
            edits.extend(self.import_mutations(annotation_replacements.keys(), rationale=rationale))
            return tuple(edits)

        renamed = RenamedMember.require(
            snapshot,
            target,
            self.member_name,
            self.new_name,
            shadow_only=self.shadow_only,
        )
        replacements = renamed.replacements()
        annotated_files: set[str] = set()
        if annotation_source is not None:
            annotation_replacements = renamed.annotation_replacements(annotation_source)
            for file_path, ann_reps in annotation_replacements.items():
                replacements.setdefault(file_path, []).extend(ann_reps)
                annotated_files.add(file_path)
        rationale = (
            self.rationale
            or f"Rename {renamed.symbol}.{self.member_name} to {self.new_name!r} across its family."
        )
        edits = []
        for file_path, file_replacements in sorted(replacements.items()):
            ordered = sorted(file_replacements, key=lambda item: (item.start_offset, item.end_offset))
            edits.extend(SourceTextGeometry(snapshot.sources_by_file_path[file_path]).physical_edits(
                file_path=file_path,
                replacements=ordered,
                rationale=rationale,
            ))
        edits.extend(self.import_mutations(annotated_files, rationale=rationale))
        return tuple(edits)
