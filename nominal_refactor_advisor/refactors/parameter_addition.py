"""Add a parameter to a function, or to a method and every override in its family, and pass
it at every call the call proofs resolve to it.

The new parameter is always keyword-only: it goes before `**kwargs` when the header takes
them, else after the last parameter, behind a bare `*` when the header has neither `*args`
nor keyword-only parameters yet. A keyword-only parameter cannot shift what any existing
positional argument binds, so no call changes meaning except by the keyword it is given.

Each call a proof resolves to the family (the receiver typing `rename-member` uses for a
method, the module binding for a function) gets `name=EXPR`, EXPR read in the caller's own
scope; a call inside one of the declarations gaining the parameter (`super().m()` in an
override, a recursive call) forwards it as `name=name`. What the change needs first, each said
with where it is:

- every name EXPR reads bound where each call reads it (a `self.x` in a free function, a name
  the caller's scope does not bind);
- a parameter name no declaration already takes, binds or reads;
- a method whose dispatch starts at its own class: one that overrides an ancestor's is
  extended from that ancestor;
- for a call no proof resolves (`getattr` by a string, a lookup by a computed name, the
  function handed on as a value, a receiver the typing cannot place), a `default`: the
  default covers it and the call is left as it is.
"""

from __future__ import annotations

import ast
import builtins
import keyword as keyword_module
from dataclasses import dataclass, field

from nominal_refactor_advisor.ast_field_decoders import kwarg_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceTextGeometry,
    SourceTextSpanReplacement,
)
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection
from nominal_refactor_advisor.foreign_family import ClassDefinition, FunctionDefinition
from nominal_refactor_advisor.lexical_scopes import LexicalNameResolution, ScopeBindingProjection
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.local_dataflow import FunctionNode
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.answered_method import FamilySuperReads, dynamic_access
from nominal_refactor_advisor.refactors.member_move import SignatureText
from nominal_refactor_advisor.refactors.member_rename import AnnotatedRenamePayloadMixin
from nominal_refactor_advisor.refactors.omitted_optional_arg import insert_keyword_argument
from nominal_refactor_advisor.refactors.parameter_rename import (
    DirectCallProbe,
    as_function_node,
    declaring_class,
    geometry_for,
    overriding_declarations,
    require_free_parameter_name,
)

_BUILTIN_NAMES: frozenset[str] = frozenset(builtins.__dict__)

type ResolvedCall = tuple[str, ast.Call]
"""A call a proof resolves to the extended function, with the file it is in."""


@dataclass(frozen=True)
class ExtendedMethod(FamilySuperReads):
    """A family method gaining a parameter: it is passed at every call the family answers,
    `super()` calls from the family included. A use no proof resolves is collected in
    `unseen`; when a default covers such uses, `covered`, a receiver the typing cannot
    place is one of them instead of a refusal."""

    covered: bool = False
    unseen: list[str] = field(default_factory=list)

    def reached_by_string(self, where: str) -> None:
        self.unseen.append(f"{where} reaches {self.name!r} by a string")

    def answers(
        self,
        symbols: tuple[str, ...],
        where: str,
        *,
        non_nominal: bool = False,
        member_name: str | None = None,
    ) -> bool:
        try:
            return super().answers(symbols, where, non_nominal=non_nominal, member_name=member_name)
        except NeedsInput as missing:
            if not self.covered:
                raise
            self.unseen.append(str(missing))
            return False

    def calls(self) -> tuple[ResolvedCall, ...]:
        """Every call the family answers; a reference not called is unseen."""

        reached = self.reaching(self.references())
        lookup = self.lookup_reaching_family()
        if lookup is not None:
            self.unseen.append(f"a lookup by a name that is not a constant may reach {self.name!r}: {lookup}")
        found: list[ResolvedCall] = []
        for receiver, binding in reached:
            site = receiver.site
            if site is None:
                continue
            try:
                answered = site.answer(self, binding)
            except ValueError as uncalled:
                self.unseen.append(str(uncalled))
                continue
            found.append((answered.file_path, answered.call))
        return tuple(found)


@dataclass(frozen=True)
class ExtendedFunction:
    """A module-level function gaining a parameter: it is passed at every call whose callee
    the module binding resolves to it; any other reference to it is unseen."""

    snapshot: CodemodSourceSnapshot
    symbol: str
    name: str
    unseen: list[str] = field(default_factory=list)

    def calls(self) -> tuple[ResolvedCall, ...]:
        found: list[ResolvedCall] = []
        for parsed in self.snapshot.parsed_modules:
            if self.name not in parsed.source:
                continue
            index = parsed.fact(ModuleNodeIndex)
            authority = ModuleNominalBindingAuthority(parsed)
            for call in index.calls:
                if dynamic_access(call, self.name):
                    self.unseen.append(f"{parsed.file_path}:{call.lineno} reaches {self.name!r} by a string")
            for node in (*index.names(self.name), *index.attributes_by_attr.get(self.name, ())):
                if authority.qualified_name_at(node, line=node.lineno) != self.symbol:
                    continue
                parent = index.parents.get(node)
                direct = DirectCallProbe.matched_calls(parent, node) if parent is not None else []
                if direct:
                    found.append((parsed.file_path, direct[0]))
                else:
                    self.unseen.append(
                        f"{parsed.file_path}:{node.lineno} uses `{self.name}` other than by calling it"
                    )
        return tuple(found)


@dataclass(frozen=True)
class CallerScope:
    """The scope a call is evaluated in, asked which names it binds there."""

    parsed: ParsedModule
    call: ast.Call

    @property
    def index(self) -> ModuleNodeIndex:
        return self.parsed.fact(ModuleNodeIndex)

    def enclosing_function(self) -> ast.AST | None:
        """The innermost def the call runs in, past lambdas, comprehensions and classes."""

        scope = self.index.scope_of(self.call)
        while scope is not None and next(FunctionDefinition.within((scope,)), None) is None:
            scope = self.index.scope_of(scope)
        return scope

    def binds(self, name: str) -> bool:
        """Whether `name` read at the call finds a binding: in its own scope, an enclosing
        function's (a class body is seen only from its own statements), the module's, or
        the builtins."""

        index = self.index
        scope = index.scope_of(self.call)
        innermost = True
        while scope is not None:
            declarations = index.scope_declarations[scope]
            if name in declarations.global_names:
                break
            visible = innermost or next(ClassDefinition.within((scope,)), None) is None
            if visible and name in declarations.local_names | declarations.nonlocal_names:
                return True
            innermost = False
            scope = index.scope_of(scope)
        module = self.parsed.module
        module_names = ScopeBindingProjection.from_nodes(module.body, node=module).local_names
        return name in module_names or name in _BUILTIN_NAMES


def _expression(source: str, flag: str) -> tuple[str, frozenset[str]]:
    """The expression's source and the names it reads from the scope it is written in."""

    stripped = source.strip()
    try:
        tree = ast.parse(stripped, mode="exec")
        ast.parse(stripped, mode="eval")
    except SyntaxError as error:
        raise NeedsInput(f"{flag} {source!r} is not a Python expression: {error}", NeededInput.SOURCE_CHANGE) from error
    free = frozenset(
        surface.reference.id
        for surface in ModuleLexicalDependencyProjection.from_module(tree).name_bindings
        if surface.resolution is LexicalNameResolution.EXTERNAL
    )
    return stripped, free


@dataclass(frozen=True, kw_only=True)
class AddParameterOperation(AnnotatedRenamePayloadMixin, RepositorySourceReprovedOperation):
    """Add keyword-only `parameter_name` to the target function, or to the target method and
    every override of it in its family, and pass `parameter_name=caller_source` at every call
    the call proofs resolve to it. `default_source` gives the parameter a default, which
    covers the calls no proof resolves; `new_annotation` annotates it."""

    parameter_name: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    caller_source: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    default_source: str | None = codemod_payload_field(OptionalStringPayloadValueCodec(), default=None)

    def declared_entry(self) -> str:
        """The parameter as each declaration spells it."""

        name = self.parameter_name
        annotation = self.validated_annotation()
        default = None if self.default_source is None else _expression(self.default_source, "--default")[0]
        if annotation is None:
            return name if default is None else f"{name}={default}"
        return f"{name}: {annotation}" if default is None else f"{name}: {annotation} = {default}"

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        name = self.parameter_name
        if not name.isidentifier() or keyword_module.iskeyword(name):
            raise NeedsInput(f"adding a parameter needs a Python identifier, not {name!r}", NeededInput.SOURCE_CHANGE)
        entry = self.declared_entry()
        passed, passed_names = _expression(self.caller_source, "--at-callers")
        _target_id, target, target_node = self.target_node_from_context(snapshot)
        fn_node = as_function_node(target_node)
        if fn_node is None:
            raise NeedsInput(
                f"{self.operation_key()} requires a function or method target, got {type(target_node).__name__}",
                NeededInput.SOURCE_CHANGE,
            )
        change = f"adding parameter {name!r} to `{target.qualname}`"
        declarations: list[tuple[str, FunctionNode]] = [(target.file_path, fn_node)]
        reach: ExtendedMethod | ExtendedFunction
        if "." in target.qualname:
            source_class, method_name = declaring_class(snapshot, target.file_path, target.qualname)
            method = ExtendedMethod(snapshot, source_class, fn_node, covered=self.default_source is not None)
            if method.overridden:
                raise NeedsInput(
                    f"{change} needs to start where dispatch starts: it overrides {method.overridden!r}, "
                    "whose callers would not pass it",
                    NeededInput.SOURCE_CHANGE,
                )
            declarations.extend(overriding_declarations(method, method_name))
            reach = method
        else:
            module = snapshot.parsed_module_for_source_path(target.file_path)
            reach = ExtendedFunction(snapshot, f"{module.module_name}.{fn_node.name}", fn_node.name)
        for decl_path, decl_fn in declarations:
            require_free_parameter_name(decl_fn, decl_path, name, change)
        try:
            calls = reach.calls()
        except ValueError as error:
            raise NeedsInput(f"{change} needs {error}", NeededInput.SOURCE_CHANGE) from error
        if reach.unseen and self.default_source is None:
            raise NeedsInput(
                f"{change} needs --default for the uses no proof resolves to it: {'; '.join(reach.unseen)}",
                NeededInput.PROOF,
            )

        geometries: dict[str, SourceTextGeometry] = {}
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        for decl_path, decl_fn in declarations:
            start, end, text = SignatureText(geometry_for(snapshot, geometries, decl_path), decl_fn).appended_keyword(entry)
            replacements.setdefault(decl_path, []).append(
                SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text)
            )
        extended = frozenset(decl_fn for _decl_path, decl_fn in declarations)
        takes_kwargs = any(kwarg_parameters(decl_fn.args) for _decl_path, decl_fn in declarations)
        refusals: list[str] = []
        for file_path, call in calls:
            where = f"{file_path}:{call.lineno}"
            keywords = CallKeywords.of(call.keywords)
            if name in keywords.names:
                refusals.append(f"{where} already passes {name!r}")
                continue
            if keywords.splats and takes_kwargs:
                refusals.append(f"{where} passes `**`, which may already hold {name!r}")
                continue
            caller = CallerScope(snapshot.parsed_module_for_source_path(file_path), call)
            if caller.enclosing_function() in extended:
                source = name
            else:
                unbound = sorted(read for read in passed_names if not caller.binds(read))
                if unbound:
                    refusals.append(f"{where} does not bind {', '.join(map(repr, unbound))} for `{passed}`")
                    continue
                source = passed
            replacements.setdefault(file_path, []).append(
                insert_keyword_argument(geometry_for(snapshot, geometries, file_path), call, name, source)
            )
        if refusals:
            raise NeedsInput(f"{change} needs {'; '.join(refusals)}", NeededInput.SOURCE_CHANGE)

        rationale = self.rationale or f"Add keyword-only parameter {name!r} to `{target.qualname}` and its callers."
        edits: list[NominalSourceEdit] = []
        for file_path, file_replacements in sorted(replacements.items()):
            ordered = sorted(file_replacements, key=lambda item: (item.start_offset, item.end_offset))
            edits.extend(
                geometry_for(snapshot, geometries, file_path).physical_edits(
                    file_path=file_path, replacements=ordered, rationale=rationale,
                )
            )
        edits.extend(self.import_mutations((path for path, _fn in declarations), rationale=rationale))
        return tuple(edits)
