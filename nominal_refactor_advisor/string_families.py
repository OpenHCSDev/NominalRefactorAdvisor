"""String keys that select behaviour, joined across sites into the family they spell.

A string compared with literals to pick a branch is a nominal key kept by hand
(paper1 Thm 3.2). One site is `StringKindDispatchDetector`'s; the family is the
cross-site object: every place that tests the same key with overlapping literals.

Per module, `StringKeySiteFamily` records each selecting site: the key it tests,
each literal's branch (normalized), the default branch, whether the default
refuses (a closed set) and whether the site is a boundary decoder (a raw mapping
read, or every arm building its own class). Across the scan, `StringFamily` joins
the sites of one key whose literals overlap or that share a module, and builds
the confusability graph:
two literals are joined when some site sends them to different branches, a
literal a site does not name taking that site's default. Literals no edge joins
agree at every site, so they are one member spelled several ways; the fewest
members that keep every site's answer is the graph's chromatic number, exactly
for small families and by greedy colouring, between the largest clique found and
the colouring, above that.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_annotation_types import (
    _dotted_name,
    _extract_imports,
    _parse_annotation_expr,
)
from nominal_refactor_advisor.ast_field_decoders import match_guards, match_patterns
from nominal_refactor_advisor.ast_tools import (
    ParsedModule,
    PresenceSiteModuleFamilyMixin,
)
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.observation_families import ShapeFamily
from nominal_refactor_advisor.observation_shapes import LinenoSymbolObservationMixin
from nominal_refactor_advisor.role_suffixes import AstNodeVisitorDispatch
from nominal_refactor_advisor.source_location import SourceLocation

FALLS_THROUGH = "<falls through>"
"""The branch of a literal a chain names no arm for and has no else: the code after it."""
REFUSES = "<refuses>"
"""An else that raises: the literal set is closed."""
EXACT_COLOURING_LIMIT = 12
"""Families up to this many literals are coloured exactly; larger ones greedily."""
DECODER_NAMES = frozenset({"decode", "parse", "from_wire", "from_json", "from_dict", "load", "loads", "member_named"})
"""Function names whose string tests read a foreign value: the one place strings belong."""
_AST_CLASS_NAMES: frozenset[str] = frozenset(
    name
    for name, value in vars(ast).items()
    if value.__class__ is type and issubclass(value, ast.AST)
)
_AST_NODE_PRODUCERS: frozenset[str] = frozenset({"ast.parse"})
_AST_NODE_ITERATORS: frozenset[str] = frozenset({"ast.walk", "ast.iter_child_nodes"})
_AST_WRAPPER_TYPES: frozenset[str] = frozenset(
    {"Optional", "Union", "Annotated", "ClassVar", "Final"}
)
_AST_SEQUENCE_TYPES: frozenset[str] = frozenset(
    {
        "list",
        "tuple",
        "set",
        "frozenset",
        "Sequence",
        "MutableSequence",
        "Iterable",
        "Iterator",
        "Collection",
        "List",
        "Tuple",
        "Set",
        "FrozenSet",
    }
)
_AST_STRING_FIELDS: frozenset[str] = frozenset(
    {"name", "id", "attr", "arg", "asname", "module", "rest"}
)


class _StdlibAstModuleContext:
    """Per-module resolver for local variables statically proved to hold stdlib `ast.AST` nodes."""

    def __init__(self, parsed_module: ParsedModule) -> None:
        self._imports = _extract_imports(parsed_module.module_name, parsed_module.module)
        self.imports_ast = any(
            target == "ast" or target.startswith("ast.")
            for target in self._imports.values()
        )
        self._visitor_methods: set[int] = set()
        if self.imports_ast:
            for node in ast.walk(parsed_module.module):
                match node:
                    case ast.ClassDef(bases=bases, body=body) if any(
                        self._resolves_target(base) in AstNodeVisitorDispatch.roots
                        for base in bases
                    ):
                        for stmt in body:
                            match stmt:
                                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if (
                                    AstNodeVisitorDispatch.dispatches(name) or name == "generic_visit"
                                ):
                                    self._visitor_methods.add(id(stmt))

    def _resolves_target(self, expr: ast.expr) -> str | None:
        dotted = _dotted_name(expr)
        if dotted is None:
            return None
        head, sep, tail = dotted.partition(".")
        imported = self._imports.get(head)
        if imported is None:
            return None
        return f"{imported}.{tail}" if sep else imported

    def is_ast_class_expr(self, expr: ast.expr) -> bool:
        resolved = _parse_annotation_expr(expr)
        match resolved:
            case ast.Tuple(elts=elts) if elts:
                return all(self.is_ast_class_expr(elt) for elt in elts)
            case ast.BinOp(op=ast.BitOr(), left=left, right=right):
                left_is_none = self._is_none_expr(left)
                right_is_none = self._is_none_expr(right)
                if left_is_none:
                    return self.is_ast_class_expr(right)
                if right_is_none:
                    return self.is_ast_class_expr(left)
                return self.is_ast_class_expr(left) and self.is_ast_class_expr(right)
            case ast.Subscript(value=base, slice=inner):
                leaf = (_dotted_name(base) or "").rpartition(".")[2]
                if leaf in _AST_WRAPPER_TYPES:
                    match inner:
                        case ast.Tuple(elts=elts):
                            arms = [e for e in elts if not self._is_none_expr(e)]
                            if leaf == "Annotated":
                                return bool(elts) and self.is_ast_class_expr(elts[0])
                            return bool(arms) and all(self.is_ast_class_expr(a) for a in arms)
                    return self.is_ast_class_expr(inner)
                return False
        target = self._resolves_target(resolved)
        if target is None or not target.startswith("ast."):
            return False
        return target.partition(".")[2] in _AST_CLASS_NAMES

    def is_ast_sequence_annotation(self, expr: ast.expr) -> bool:
        resolved = _parse_annotation_expr(expr)
        match resolved:
            case ast.Subscript(value=base, slice=inner):
                leaf = (_dotted_name(base) or "").rpartition(".")[2]
                if leaf in _AST_SEQUENCE_TYPES:
                    match inner:
                        case ast.Tuple(elts=[first, ast.Constant(value=val)]) if val is Ellipsis:
                            return self.is_ast_class_expr(first)
                        case ast.Tuple(elts=elts) if elts:
                            return all(self.is_ast_class_expr(elt) for elt in elts)
                    return self.is_ast_class_expr(inner)
        return False

    @staticmethod
    def _is_none_expr(expr: ast.expr) -> bool:
        match expr:
            case ast.Constant(value=None) | ast.Name(id="None"):
                return True
        return False

    def initial_scope(
        self, function: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> tuple[frozenset[str], frozenset[str]]:
        if not self.imports_ast:
            return frozenset(), frozenset()
        ast_vars: set[str] = set()
        ast_seqs: set[str] = set()
        all_args = (
            *function.args.posonlyargs,
            *function.args.args,
            *function.args.kwonlyargs,
        )
        for arg in all_args:
            match arg:
                case ast.arg(annotation=None):
                    continue
                case ast.arg(annotation=ann):
                    if self.is_ast_class_expr(ann):
                        ast_vars.add(arg.arg)
                    elif self.is_ast_sequence_annotation(ann):
                        ast_seqs.add(arg.arg)
        if id(function) in self._visitor_methods:
            positional = (*function.args.posonlyargs, *function.args.args)
            if len(positional) >= 2:
                ast_vars.add(positional[1].arg)
        return frozenset(ast_vars), frozenset(ast_seqs)

    def expr_is_ast_node(self, expr: ast.expr, ast_vars: frozenset[str]) -> bool:
        match expr:
            case ast.Name(id=name):
                return name in ast_vars
            case ast.Attribute(value=inner, attr=attr) if attr not in _AST_STRING_FIELDS:
                return self.expr_is_ast_node(inner, ast_vars)
            case ast.Call(func=fn):
                return self._resolves_target(fn) in _AST_NODE_PRODUCERS
        return False

    def expr_is_ast_sequence(
        self, expr: ast.expr, ast_vars: frozenset[str], ast_seqs: frozenset[str]
    ) -> bool:
        match expr:
            case ast.Name(id=name):
                return name in ast_seqs
            case ast.Attribute(value=inner):
                return self.expr_is_ast_node(inner, ast_vars)
            case ast.Call(func=fn):
                return self._resolves_target(fn) in _AST_NODE_ITERATORS
        return False

    def narrowed_ast_vars(self, test: ast.expr) -> frozenset[str]:
        found: set[str] = set()
        stack = [test]
        while stack:
            item = stack.pop()
            match item:
                case ast.BoolOp(op=ast.And(), values=values):
                    stack.extend(values)
                case ast.Call(
                    func=ast.Name(id="isinstance"),
                    args=[ast.Name(id=var_name), type_expr],
                    keywords=[],
                ) if self.is_ast_class_expr(type_expr):
                    found.add(var_name)
        return frozenset(found)

    def match_case_ast_vars(
        self, subject: ast.expr, pattern: ast.pattern
    ) -> frozenset[str]:
        found: set[str] = set()
        stack = [pattern]
        while stack:
            pat = stack.pop()
            match pat:
                case ast.MatchClass(cls=cls_expr):
                    if self.is_ast_class_expr(cls_expr):
                        match subject:
                            case ast.Name(id=subj_name) if pat is pattern:
                                found.add(subj_name)
                case ast.MatchAs(pattern=inner, name=bound) if inner is not None:
                    match inner:
                        case ast.MatchClass(cls=cls_expr) if self.is_ast_class_expr(cls_expr):
                            if bound:
                                found.add(bound)
                            match subject:
                                case ast.Name(id=subj_name) if pat is pattern:
                                    found.add(subj_name)
                    stack.append(inner)
                case ast.MatchOr(patterns=alts) if alts:
                    if all(self._pattern_matches_ast_class(alt) for alt in alts):
                        match subject:
                            case ast.Name(id=subj_name) if pat is pattern:
                                found.add(subj_name)
        return frozenset(found)

    def _pattern_matches_ast_class(self, pat: ast.pattern) -> bool:
        match pat:
            case ast.MatchClass(cls=cls_expr):
                return self.is_ast_class_expr(cls_expr)
            case ast.MatchAs(pattern=inner) if inner is not None:
                return self._pattern_matches_ast_class(inner)
        return False

    def is_ast_attribute_subject(
        self, subject: ast.expr, ast_vars: frozenset[str]
    ) -> bool:
        if not ast_vars:
            return False
        match subject:
            case ast.Attribute(value=receiver):
                return self.expr_is_ast_node(receiver, ast_vars)
        return False


def _behaviour(body: list[ast.stmt]) -> str:
    """One branch, normalized: its statements without positions or comments; no
    statements is the code after the test."""

    if not body:
        return FALLS_THROUGH
    return ast.dump(ast.Module(body=body, type_ignores=[]), annotate_fields=False)


def _refuses(body: list[ast.stmt]) -> bool:
    return len(body) == 1 and isinstance(body[0], ast.Raise)


def _key(subject: ast.expr) -> str:
    """What a site tests, as sites elsewhere spell it: the attribute read, or the bare name."""

    match subject:
        case ast.Attribute(attr=attr):
            return attr
        case ast.Name(id=name):
            return name
        case ast.Call(func=ast.Attribute(attr="get"), args=[ast.Constant(value=str() as name), *_]):
            return name
        case ast.Subscript(slice=ast.Constant(value=str() as name)):
            return name
    return ""


def _raw_read(subject: ast.expr) -> bool:
    """A value read off a mapping (`d["kind"]`, `d.get("kind")`): foreign until decoded."""

    match subject:
        case ast.Subscript(slice=ast.Constant(value=str())):
            return True
        case ast.Call(func=ast.Attribute(attr="get"), args=[ast.Constant(value=str()), *_]):
            return True
    return False


def _builds_a_class(body: list[ast.stmt]) -> bool:
    """`return Name(...)` or `return Name`: an arm that decodes to its own class."""

    match body:
        case [ast.Return(value=ast.Call(func=ast.Name(id=name)) | ast.Name(id=name))]:
            return name[:1].isupper()
    return False


def _literals(test: ast.expr) -> tuple[ast.expr, tuple[str, ...], bool] | None:
    """`x == "a"`, `"a" == x`, `x in ("a", "b")`, `x.startswith("a")`: the subject,
    its literals, and whether the test is negated (`!=`, `not in`), so that its
    literals take the else branch and every other value the body."""

    match test:
        case ast.Compare(left=left, ops=[ast.Eq() | ast.NotEq() as op], comparators=[ast.Constant(value=str() as literal)]):
            return left, (literal,), isinstance(op, ast.NotEq)
        case ast.Compare(left=ast.Constant(value=str() as literal), ops=[ast.Eq() | ast.NotEq() as op], comparators=[right]):
            return right, (literal,), isinstance(op, ast.NotEq)
        case ast.Compare(left=left, ops=[ast.In() | ast.NotIn() as op], comparators=[ast.Tuple(elts=elements) | ast.Set(elts=elements) | ast.List(elts=elements)]):
            values = tuple(e.value for e in elements if isinstance(e, ast.Constant) and isinstance(e.value, str))
            if values and len(values) == len(elements):
                return left, values, isinstance(op, ast.NotIn)
        case ast.Call(func=ast.Attribute(value=subject, attr="startswith"), args=[ast.Constant(value=str() as prefix)]):
            return subject, (prefix + "*",), False
    return None


@dataclass(frozen=True)
class StringKeySite(LinenoSymbolObservationMixin):
    """One place a string selects a branch: what it tests and where each literal goes."""

    file_path: str
    lineno: int
    symbol: str
    key: str
    subject: str
    arms: tuple[tuple[str, str], ...]
    """Each literal with its branch."""
    default: str
    """The branch of a literal the site names no arm for."""
    boundary: bool
    """The site decodes a foreign value: a raw mapping read, a decoder, or one class per arm."""

    @property
    def closed(self) -> bool:
        return self.default == REFUSES

    @property
    def location(self) -> SourceLocation:
        return SourceLocation(self.file_path, self.lineno, self.symbol)

    @property
    def literals(self) -> frozenset[str]:
        return frozenset(literal for literal, _branch in self.arms)

    def branch(self, literal: str) -> str:
        """Where this site sends `literal`: its arm, or the default."""

        return dict(self.arms).get(literal, self.default)


StringKeySiteModule = declare_record('StringKeySiteModule', [('module_name', 'str'), ('sites', 'tuple[StringKeySite, ...]')])


def _iter_module_functions(
    stmts: list[ast.stmt],
) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Yield every FunctionDef/AsyncFunctionDef in `stmts` without walking expressions."""

    stack: list[list[ast.stmt]] = [stmts]
    while stack:
        block = stack.pop()
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield stmt
                stack.append(stmt.body)
            elif isinstance(stmt, ast.ClassDef):
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
                stack.append(stmt.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                stack.append(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                stack.append(stmt.body)
                for handler in stmt.handlers:
                    stack.append(handler.body)
                if stmt.orelse:
                    stack.append(stmt.orelse)
                if stmt.finalbody:
                    stack.append(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    stack.append(case.body)


class StringKeySiteFamily(
    PresenceSiteModuleFamilyMixin, ShapeFamily[StringKeySiteModule]
):
    """Every if/elif chain and match statement whose arms select by string literal."""

    item_type = StringKeySiteModule

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[StringKeySiteModule]:
        return [StringKeySiteModule(parsed_module.module_name, tuple(cls.sites(parsed_module)))]

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[StringKeySite]:
        ast_ctx = _StdlibAstModuleContext(parsed_module)
        for function in _iter_module_functions(parsed_module.module.body):
            decoder = function.name in DECODER_NAMES
            nested: set[int] = set()
            init_vars, init_seqs = ast_ctx.initial_scope(function)
            for node, ast_vars in cls._walk_statements(
                function.body, ast_ctx, init_vars, init_seqs
            ):
                if isinstance(node, ast.If) and id(node) not in nested:
                    site = cls.chain(
                        parsed_module, function, node, nested, decoder, ast_ctx, ast_vars
                    )
                elif isinstance(node, ast.Match):
                    site = cls.matched(
                        parsed_module, function, node, decoder, ast_ctx, ast_vars
                    )
                else:
                    continue
                if site is not None:
                    yield site

    @classmethod
    def _walk_statements(
        cls,
        body: list[ast.stmt],
        ast_ctx: _StdlibAstModuleContext,
        ast_vars: frozenset[str],
        ast_seqs: frozenset[str],
    ) -> Iterator[tuple[ast.stmt, frozenset[str]]]:
        """Yield this function's own `If`/`Match` statements with their lexically narrowed
        stdlib `ast.*` variable names, never entering nested functions or classes."""

        cur_vars = ast_vars
        cur_seqs = ast_seqs
        for stmt in body:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    continue
                case ast.AnnAssign(target=ast.Name(id=name), annotation=ann):
                    if ast_ctx.imports_ast:
                        if ast_ctx.is_ast_class_expr(ann):
                            cur_vars = cur_vars | {name}
                        elif ast_ctx.is_ast_sequence_annotation(ann):
                            cur_seqs = cur_seqs | {name}
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    if ast_ctx.imports_ast:
                        if ast_ctx.expr_is_ast_node(value, cur_vars):
                            cur_vars = cur_vars | {name}
                        elif ast_ctx.expr_is_ast_sequence(value, cur_vars, cur_seqs):
                            cur_seqs = cur_seqs | {name}
                case ast.If(test=test, body=if_body, orelse=orelse):
                    yield stmt, cur_vars
                    narrowed = (
                        cur_vars | ast_ctx.narrowed_ast_vars(test)
                        if ast_ctx.imports_ast
                        else cur_vars
                    )
                    yield from cls._walk_statements(if_body, ast_ctx, narrowed, cur_seqs)
                    yield from cls._walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
                case ast.For(target=target, iter=iter_expr, body=loop_body, orelse=orelse) | ast.AsyncFor(
                    target=target, iter=iter_expr, body=loop_body, orelse=orelse
                ):
                    loop_vars = cur_vars
                    if ast_ctx.imports_ast and ast_ctx.expr_is_ast_sequence(
                        iter_expr, cur_vars, cur_seqs
                    ):
                        match target:
                            case ast.Name(id=loop_name):
                                loop_vars = cur_vars | {loop_name}
                    yield from cls._walk_statements(loop_body, ast_ctx, loop_vars, cur_seqs)
                    yield from cls._walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
                case ast.While(body=loop_body, orelse=orelse):
                    yield from cls._walk_statements(loop_body, ast_ctx, cur_vars, cur_seqs)
                    yield from cls._walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
                case ast.With(body=with_body) | ast.AsyncWith(body=with_body):
                    yield from cls._walk_statements(with_body, ast_ctx, cur_vars, cur_seqs)
                case ast.Try(body=try_body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(
                    body=try_body, handlers=handlers, orelse=orelse, finalbody=finalbody
                ):
                    yield from cls._walk_statements(try_body, ast_ctx, cur_vars, cur_seqs)
                    for handler in handlers:
                        yield from cls._walk_statements(handler.body, ast_ctx, cur_vars, cur_seqs)
                    yield from cls._walk_statements(orelse, ast_ctx, cur_vars, cur_seqs)
                    yield from cls._walk_statements(finalbody, ast_ctx, cur_vars, cur_seqs)
                case ast.Match(subject=subject, cases=cases):
                    yield stmt, cur_vars
                    for case in cases:
                        case_vars = (
                            cur_vars | ast_ctx.match_case_ast_vars(subject, case.pattern)
                            if ast_ctx.imports_ast
                            else cur_vars
                        )
                        yield from cls._walk_statements(case.body, ast_ctx, case_vars, cur_seqs)

    @staticmethod
    def _site(
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        node: ast.stmt,
        subject: ast.expr,
        arms: list[tuple[str, list[ast.stmt]]],
        default: list[ast.stmt] | None,
        decoder: bool,
        ast_ctx: _StdlibAstModuleContext,
        ast_vars: frozenset[str],
    ) -> StringKeySite | None:
        if not arms or not _key(subject):
            return None
        if ast_ctx.is_ast_attribute_subject(subject, ast_vars):
            return None
        default_branch = FALLS_THROUGH if default is None else REFUSES if _refuses(default) else _behaviour(default)
        return StringKeySite(
            file_path=parsed_module.file_path,
            lineno=node.lineno,
            symbol=f"{parsed_module.module_name}.{function.name}",
            key=_key(subject),
            subject=ast.unparse(subject),
            arms=tuple(sorted((literal, _behaviour(body)) for literal, body in arms)),
            default=default_branch,
            boundary=decoder or _raw_read(subject) or all(_builds_a_class(body) for _literal, body in arms),
        )

    @classmethod
    def chain(
        cls,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        node: ast.If,
        nested: set[int],
        decoder: bool,
        ast_ctx: _StdlibAstModuleContext,
        ast_vars: frozenset[str],
    ) -> StringKeySite | None:
        """An if/elif chain testing one subject: each `elif` is the next arm, the last `else` the default.

        A negated first test is a site of its own: its literals take the else, and
        everything else the body; a negated test later in a chain ends it."""

        arms: list[tuple[str, list[ast.stmt]]] = []
        subject_text: str | None = None
        subject: ast.expr | None = None
        current: ast.If | None = node
        default: list[ast.stmt] | None = None
        while current is not None:
            found = _literals(current.test)
            if found is None or (found[2] and arms):
                default = [current]
                break
            tested, literals, negated = found
            if subject_text is None:
                subject_text, subject = ast.unparse(tested), tested
            elif ast.unparse(tested) != subject_text:
                default = [current]
                break
            if negated:
                arms.extend((literal, current.orelse) for literal in literals)
                default = current.body
                break
            arms.extend((literal, current.body) for literal in literals)
            nested.add(id(current))
            match current.orelse:
                case [ast.If() as following]:
                    current = following
                case []:
                    current = None
                case orelse:
                    default, current = orelse, None
        if subject is None:
            return None
        return cls._site(
            parsed_module, function, node, subject, arms, default, decoder, ast_ctx, ast_vars
        )

    @classmethod
    def matched(
        cls,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        node: ast.Match,
        decoder: bool,
        ast_ctx: _StdlibAstModuleContext,
        ast_vars: frozenset[str],
    ) -> StringKeySite | None:
        arms: list[tuple[str, list[ast.stmt]]] = []
        default: list[ast.stmt] | None = None
        for case in node.cases:
            literals = cls.pattern_literals(case.pattern)
            if literals:
                arms.extend((literal, case.body) for literal in literals)
            elif isinstance(case.pattern, ast.MatchAs) and not match_patterns(
                case.pattern
            ) and not match_guards(case):
                default = case.body
        return cls._site(
            parsed_module, function, node, node.subject, arms, default, decoder, ast_ctx, ast_vars
        )

    @staticmethod
    def pattern_literals(pattern: ast.pattern) -> tuple[str, ...]:
        match pattern:
            case ast.MatchValue(value=ast.Constant(value=str() as literal)):
                return (literal,)
            case ast.MatchOr(patterns=patterns):
                found = tuple(
                    p.value.value for p in patterns
                    if isinstance(p, ast.MatchValue) and isinstance(p.value, ast.Constant) and isinstance(p.value.value, str)
                )
                return found if len(found) == len(patterns) else ()
        return ()


@dataclass(frozen=True)
class StringFamily:
    """The sites of one key whose literals overlap, and the members they need."""

    key: str
    sites: tuple[StringKeySite, ...]

    @classmethod
    def joined(cls, sites: Iterable[StringKeySite]) -> tuple[StringFamily, ...]:
        """Sites of one key, joined when their literals overlap or they share a module:
        one module's tests of a key are one family even split one literal per function;
        across modules, a shared literal is the evidence (union-find over sites)."""

        by_key: dict[str, list[StringKeySite]] = defaultdict(list)
        for site in sites:
            by_key[site.key].append(site)
        families = []
        for key, keyed in sorted(by_key.items()):
            parent = list(range(len(keyed)))

            def find(index: int) -> int:
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = parent[index]
                return index

            owners: dict[tuple[str, str], int] = {}
            for index, site in enumerate(keyed):
                anchors = [("literal", literal) for literal in site.literals]
                if site.subject != site.key:
                    anchors.append(("module", site.file_path))
                for anchor in anchors:
                    if anchor in owners:
                        parent[find(index)] = find(owners[anchor])
                    else:
                        owners[anchor] = index
            groups: dict[int, list[StringKeySite]] = defaultdict(list)
            for index, site in enumerate(keyed):
                groups[find(index)].append(site)
            families.extend(
                cls(key, tuple(sorted(group, key=lambda s: (s.file_path, s.lineno))))
                for _root, group in sorted(groups.items())
            )
        return tuple(families)

    @cached_property
    def literals(self) -> tuple[str, ...]:
        return tuple(sorted(frozenset().union(*(site.literals for site in self.sites))))

    @cached_property
    def edges(self) -> frozenset[tuple[str, str]]:
        """Literal pairs some site sends to different branches: they cannot share a member."""

        found = set()
        for index, first in enumerate(self.literals):
            for second in self.literals[index + 1 :]:
                if any(site.branch(first) != site.branch(second) for site in self.sites):
                    found.add((first, second))
        return frozenset(found)

    @cached_property
    def members(self) -> tuple[tuple[str, ...], ...]:
        """The fewest literal groups that keep every site's answer: a colouring of `edges`."""

        colours = self._colouring()
        groups: dict[int, list[str]] = defaultdict(list)
        for literal in self.literals:
            groups[colours[literal]].append(literal)
        return tuple(sorted(tuple(group) for group in groups.values()))

    @property
    def exact(self) -> bool:
        """Whether `members` is the minimum (paper1 Thm 3.2's chromatic number) or a greedy bound."""

        return len(self.literals) <= EXACT_COLOURING_LIMIT

    @cached_property
    def clique(self) -> int:
        """A lower bound on the member count: the largest clique the greedy search finds."""

        neighbours = self._neighbours()
        best = 1 if self.literals else 0
        for start in self.literals:
            clique = [start]
            for literal in sorted(neighbours[start], key=lambda l: -len(neighbours[l])):
                if all(literal in neighbours[member] for member in clique):
                    clique.append(literal)
            best = max(best, len(clique))
        return best

    def _neighbours(self) -> dict[str, set[str]]:
        neighbours: dict[str, set[str]] = {literal: set() for literal in self.literals}
        for first, second in self.edges:
            neighbours[first].add(second)
            neighbours[second].add(first)
        return neighbours

    def _colouring(self) -> dict[str, int]:
        neighbours = self._neighbours()
        order = sorted(self.literals, key=lambda literal: (-len(neighbours[literal]), literal))
        greedy: dict[str, int] = {}
        for literal in order:
            used = {greedy[other] for other in neighbours[literal] if other in greedy}
            greedy[literal] = next(colour for colour in range(len(order) + 1) if colour not in used)
        if not self.exact:
            return greedy
        bound = max(greedy.values(), default=-1) + 1
        for count in range(self.clique, bound):
            found = self._colour_with(order, neighbours, count, {})
            if found is not None:
                return found
        return greedy

    def _colour_with(
        self, order: list[str], neighbours: dict[str, set[str]], count: int, given: dict[str, int]
    ) -> dict[str, int] | None:
        if len(given) == len(order):
            return dict(given)
        literal = order[len(given)]
        used = {given[other] for other in neighbours[literal] if other in given}
        for colour in range(min(count, max(given.values(), default=-1) + 2)):
            if colour in used:
                continue
            given[literal] = colour
            found = self._colour_with(order, neighbours, count, given)
            if found is not None:
                return found
            del given[literal]
        return None

    @property
    def merges(self) -> tuple[tuple[str, ...], ...]:
        """Members spelled by more than one literal: one member, many spellings."""

        return tuple(member for member in self.members if len(member) > 1)

    @property
    def boundary_share(self) -> float:
        return sum(site.boundary for site in self.sites) / len(self.sites)

    @property
    def confidence(self) -> float:
        """How likely the strings are a hand-kept identity rather than a wire boundary,
        uncalibrated: more sites and a closed set raise it; decoder sites lower it."""

        log_odds = (
            1.0 * math.log(len(self.sites))
            + 0.5 * math.log(len(self.literals))
            + (0.5 if any(site.closed for site in self.sites) else 0.0)
            + (0.5 if self.merges else 0.0)
            - 3.0 * self.boundary_share
        )
        return 1.0 / (1.0 + math.exp(-log_odds))

    @property
    def weight(self) -> int:
        """Sites times literals: how much hand-kept identity the family carries."""

        return len(self.sites) * len(self.literals)


__all__ = (
    "StringFamily",
    "StringKeySite",
    "StringKeySiteFamily",
    "StringKeySiteModule",
)
