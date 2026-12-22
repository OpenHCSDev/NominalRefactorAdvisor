from __future__ import annotations
import ast
import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Self, TypeGuard
from metaclass_registry import AutoRegisterMeta, extract_key_from_class_name
from nominal_refactor_advisor import ast_field_decoders, ast_projection
from nominal_refactor_advisor.ast_projection import LOOP_STATEMENT_NODES
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule
from nominal_refactor_advisor.class_families.declarative import declare_member
from nominal_refactor_advisor.codemod_declaration_source import PythonExpressionSourceFormatter
from nominal_refactor_advisor.codemod_foreign_family_source import FunctionRewriteAuthority, ImportedClassReference
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceFileCreation, SourceLineSpan, SourceTextGeometry, SourceTextMutation, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.declared_receivers import DeclaredInstance, ElementStep, ReceiverPath
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ProbeOwnerResolver
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.cases_family import handback
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer
from nominal_refactor_advisor.registry_identity import DEFAULT_REGISTRY_KEY_ATTRIBUTE
from nominal_refactor_advisor.source_index import AstTargetDigest

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
FUNCTION_CLASSES = frozenset(('FunctionDef', 'AsyncFunctionDef', 'Lambda'))
GENERATED_MODULE = 'ast_field_decoders'
_WRAP_PARENS_TYPES = (ast.BoolOp, ast.NamedExpr, ast.IfExp, ast.Lambda)

def _same_expression(left: ast.AST, right: ast.AST) -> bool: return ast.dump(left) == ast.dump(right)

def _none_probe(node: ast.AST) -> TypeGuard[ast.Compare]:
    match node:
        case ast.Compare(left=ast.Attribute(), ops=[ast.Is() | ast.IsNot()], comparators=[ast.Constant(value=None)]): return True
    return False

def _attr_reads_in(roots: Iterable[ast.AST], subject: ast.expr, field: str) -> list[ast.Attribute]:
    return [n for root in roots for n in ast.walk(root) if isinstance(n, ast.Attribute) and n.attr == field and _same_expression(n.value, subject)]

def _reads_same_attribute(nodes: Iterable[ast.AST], subject: ast.expr, field: str) -> bool: return bool(_attr_reads_in(nodes, subject, field))

def _rename_attr_reads_in_text(geometry: SourceTextGeometry, roots: Iterable[ast.AST], base_offset: int, text: str, subject: ast.expr, field: str, name: str) -> str:
    for rnode in sorted(_attr_reads_in(roots, subject, field), key=lambda r: geometry.required_node_offsets(r)[0], reverse=True):
        rs, re_ = geometry.required_node_offsets(rnode)
        text = text[:rs - base_offset] + name + text[re_ - base_offset:]
    return text

def _render_conjunction(geometry: SourceTextGeometry, parts: tuple[ast.expr, ...], subject: ast.expr, field: str, name: str, *, rename: bool) -> str:
    rendered: list[str] = []
    for part in parts:
        ps, pe = geometry.required_node_offsets(part)
        text = geometry.source[ps:pe]
        if rename: text = _rename_attr_reads_in_text(geometry, (part,), ps, text, subject, field, name)
        if isinstance(part, _WRAP_PARENS_TYPES): text = f'({text})'
        rendered.append(text)
    return ' and '.join(rendered)

def _check_fresh_present_name(authority: OptionalAstFieldAuthority, decoder: type[OptionalAstFieldDecoder], anchor: ast.AST, roots: Iterable[ast.AST]) -> str:
    if (name := decoder.present_name()) in authority.bound_names or any(isinstance(n, ast.Name) and n.id == name for root in roots for n in ast.walk(root)):
        raise authority.refusal(anchor, f'`{name}` is already used here')
    return name

def _check_no_rebind(authority: OptionalAstFieldAuthority, subject: ast.expr, roots: Iterable[ast.AST], msg: str) -> None:
    probed = {p.id for p in ast.walk(subject) if isinstance(p, ast.Name)}
    for root in roots:
        for node in ast.walk(root):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in probed:
                raise authority.refusal(node, msg)

def _replace_attribute_in_ast(node: ast.AST, subject: ast.expr, field: str, replacement_name: str) -> ast.AST:
    def _walk(cur: ast.AST) -> ast.AST:
        if isinstance(cur, ast.Attribute) and cur.attr == field and _same_expression(cur.value, subject): return ast.Name(id=replacement_name, ctx=cur.ctx)
        for fname, val in ast.iter_fields(cur):
            if isinstance(val, list): setattr(cur, fname, [_walk(i) if isinstance(i, ast.AST) else i for i in val])
            elif isinstance(val, ast.AST): setattr(cur, fname, _walk(val))
        return cur
    return _walk(ast.fix_missing_locations(node))

@dataclass(frozen=True)
class ProbeSite(ABC):
    decoder: type[OptionalAstFieldDecoder]
    probe: ast.Compare
    variable: str
    @classmethod
    @abstractmethod
    def at(cls, probe: ast.Compare, authority: OptionalAstFieldAuthority) -> Self | None: raise NotImplementedError
    @abstractmethod
    def replacements(self, authority: OptionalAstFieldAuthority) -> tuple[SourceTextSpanReplacement, ...]: raise NotImplementedError
    anchor = AliasProperty[ast.AST]('probe')
    @staticmethod
    def probed(probe: ast.Compare, decoder: type[CollectionDecoder], absent: bool) -> str | None:
        match probe:
            case ast.Compare(left=ast.Attribute(value=ast.Name(id=variable), attr=attribute), ops=[operator], comparators=[ast.Constant(value=None)]) if attribute in decoder.field_names() and isinstance(operator, ast.Is if absent else ast.IsNot):
                return variable
        return None

@dataclass(frozen=True)
class CollectionProbeSite(ProbeSite):
    decoder: type[CollectionDecoder]
    @staticmethod
    def drops_cleanly(probe: ast.Compare, conjunction: ast.BoolOp) -> bool:
        return not any(isinstance(n, ast.Call) for v in conjunction.values[:next(i for i, v in enumerate(conjunction.values) if v is probe)] for n in ast.walk(v))
    @staticmethod
    def dropped_operand(geometry: SourceTextGeometry, probe: ast.Compare, conjunction: ast.BoolOp) -> SourceTextSpanReplacement:
        values = conjunction.values
        index = next(i for i, v in enumerate(values) if v is probe)
        start, end = geometry.required_node_offsets(probe)
        if index == 0: end, _ = geometry.required_node_offsets(values[1])
        else: _, start = geometry.required_node_offsets(values[index - 1])
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source='')
    def renamed_field_reads(self, authority: OptionalAstFieldAuthority, scope: ast.AST, skip: ast.AST) -> tuple[SourceTextSpanReplacement, ...]:
        skipped = {id(n) for n in ast.walk(skip)}
        field_reads = tuple(n for n in ast.walk(scope) if id(n) not in skipped and isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == self.variable)
        read_owners = {id(n.value) for n in field_reads}
        for node in ast.walk(scope):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id == self.variable and id(node) not in skipped and id(node) not in read_owners:
                raise authority.refusal(node, f'`{self.variable}` is used as an ast node, not by field')
        replacements = []
        for node in field_reads:
            if node.attr not in self.decoder.present_attributes: raise authority.refusal(node, f'`{self.variable}.{node.attr}` has no answer on the present element of {self.decoder.collection_owner}')
            if node.attr in self.decoder.field_names():
                _, end = authority.geometry.required_node_offsets(node)
                replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=end - len(node.attr), end_offset=end, replacement_source=self.decoder.present_field))
        return tuple(replacements)

@dataclass(frozen=True)
class QuantifiedProbeSite(CollectionProbeSite):
    call: ast.Call
    iterable: ast.expr
    remainder: tuple[ast.expr, ...]
    @classmethod
    def at(cls, probe, authority):
        parents, decoder = authority.parents, authority.decoder
        generator, elt_probe, remainder = parents.get(probe), probe, ()
        if isinstance(generator, ast.BoolOp) and isinstance(generator.op, ast.And):
            if generator.values[0] is not probe: return None
            remainder, elt_probe, generator = tuple(generator.values[1:]), generator, parents.get(generator)
        match generator:
            case ast.GeneratorExp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=name), iter=iterable, ifs=[])]) if elt is elt_probe: pass
            case _: return None
        match (call := parents.get(generator)):
            case ast.Call(func=ast.Name(id='any'), args=[only], keywords=[]) if only is generator and not remainder: variable = cls.probed(probe, decoder, absent=True)
            case ast.Call(func=ast.Name(id='all'), args=[only], keywords=[]) if only is generator: variable = cls.probed(probe, decoder, absent=False)
            case _: return None
        return cls(decoder, probe, variable, call, iterable, remainder) if variable == name and authority.iterates_elements(iterable) else None
    def replacements(self, authority):
        geometry = authority.geometry
        start, end = geometry.required_node_offsets(self.call)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.call, 'the quantifier holds a comment')
        iterable_source = authority.source_of(self.iterable)
        absent = f'{self.decoder.collected(iterable_source)}.{self.decoder.absent}'
        candidate = authority.truth_of(self.call, absent) if isinstance(self.call.func, ast.Name) and self.call.func.id == 'any' else f'not {absent}' if not self.remainder else f"not {absent} and all({' and '.join(authority.source_of(p) for p in self.remainder)} for {self.variable} in {iterable_source})"
        replacement = authority.fit.fitted(candidate, start, end)
        if candidate.startswith('not ') and not authority.holds_boolean_operand(self.call): replacement = f'({replacement})'
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement),)

@dataclass(frozen=True)
class ComprehensionFilterProbeSite(CollectionProbeSite):
    comprehension_node: ast.AST
    clause: ast.comprehension
    condition: ast.expr
    @classmethod
    def at(cls, probe, authority):
        parents, decoder = authority.parents, authority.decoder
        condition: ast.AST = probe
        parent = parents.get(probe)
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
            if not cls.drops_cleanly(probe, parent): return None
            condition, parent = parent, parents.get(parent)
        if not isinstance(parent, ast.comprehension) or not any(c is condition for c in parent.ifs): return None
        variable = cls.probed(probe, decoder, absent=False)
        match parent.target:
            case ast.Name(id=name) if name == variable and authority.iterates_elements(parent.iter): return cls(decoder, probe, name, parents[parent], parent, condition)
        return None
    def replacements(self, authority):
        geometry = authority.geometry
        iter_s, iter_e = geometry.required_node_offsets(self.clause.iter)
        cond_s, cond_e = geometry.required_node_offsets(self.condition)
        if geometry.span_contains_comment(SourceTextSpan(iter_s, cond_e)): raise authority.refusal(self.probe, 'the filter holds a comment')
        edits = [SourceTextSpanReplacement.from_offsets(start_offset=iter_s, end_offset=iter_e, replacement_source=f'{self.decoder.collected(authority.source_of(self.clause.iter))}.{self.decoder.present}')]
        if self.condition is self.probe:
            idx = next(i for i, c in enumerate(self.clause.ifs) if c is self.condition)
            prev = self.clause.ifs[idx - 1] if idx else self.clause.iter
            rem_start = geometry.required_node_offsets(prev)[1]
            if (sep := re.fullmatch('((?:\\s*\\))*)\\s+if\\s+', geometry.source[rem_start:cond_s])) is None: raise authority.refusal(self.probe, 'the filter is not a bare `if`')
            edits.append(SourceTextSpanReplacement.from_offsets(start_offset=rem_start + len(sep.group(1)), end_offset=cond_e, replacement_source=''))
        else:
            assert isinstance(self.condition, ast.BoolOp)
            edits.append(self.dropped_operand(geometry, self.probe, self.condition))
        edits.extend(self.renamed_field_reads(authority, self.comprehension_node, self.probe))
        return (authority.fitted_rewrite(self.comprehension_node, edits),)

@dataclass(frozen=True)
class AnyPresentProbeSite(CollectionProbeSite):
    generator: ast.GeneratorExp
    conjunction: ast.BoolOp
    @classmethod
    def at(cls, probe, authority):
        parents = authority.parents
        if not (isinstance((conj := parents.get(probe)), ast.BoolOp) and isinstance(conj.op, ast.And) and cls.drops_cleanly(probe, conj)): return None
        match (gen := parents.get(conj)):
            case ast.GeneratorExp(elt=elt, generators=[ast.comprehension(target=ast.Name(id=name), iter=iterable, ifs=[])]) if elt is conj: pass
            case _: return None
        match parents.get(gen):
            case ast.Call(func=ast.Name(id='any'), args=[only], keywords=[]) if only is gen: pass
            case _: return None
        return cls(authority.decoder, probe, name, gen, conj) if cls.probed(probe, authority.decoder, absent=False) == name and authority.iterates_elements(iterable) else None
    def replacements(self, authority):
        geometry = authority.geometry
        start, end = geometry.required_node_offsets(self.generator)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.probe, 'the quantifier holds a comment')
        clause, = self.generator.generators
        is_, ie = geometry.required_node_offsets(clause.iter)
        return (authority.fitted_rewrite(self.generator, [self.dropped_operand(geometry, self.probe, self.conjunction), SourceTextSpanReplacement.from_offsets(start_offset=is_, end_offset=ie, replacement_source=f'{self.decoder.collected(authority.source_of(clause.iter))}.{self.decoder.present}'), *self.renamed_field_reads(authority, self.generator, self.probe)]),)

@dataclass(frozen=True)
class LoopGuardProbeSite(CollectionProbeSite):
    loop: ast.For
    guard: ast.If
    @classmethod
    def at(cls, probe, authority):
        parents = authority.parents
        guard = parents.get(probe)
        loop = parents.get(guard) if guard is not None else None
        match (guard, loop):
            case [ast.If(test=test, body=[ast.Continue() | ast.Return()], orelse=[]), ast.For(target=ast.Name(id=name), iter=iterable, body=[first, _, *_])] if test is probe and first is guard: pass
            case _: return None
        return cls(authority.decoder, probe, name, loop, guard) if cls.probed(probe, authority.decoder, absent=True) == name and authority.iterates_elements(iterable) else None
    def replacements(self, authority):
        geometry = authority.geometry
        if geometry.span_contains_comment(SourceTextSpan(*geometry.line_span_offsets(self.guard.lineno, self.guard.end_lineno or self.guard.lineno))): raise authority.refusal(self.guard, 'the guard holds a comment')
        deleted = geometry.statement_deletion_span(SourceLineSpan(self.guard.lineno, self.guard.end_lineno or self.guard.lineno))
        del_s, del_e = geometry.line_span_offsets(deleted.start_line, deleted.end_line)
        iter_s, iter_e = geometry.required_node_offsets(self.loop.iter)
        iter_src = authority.source_of(self.loop.iter)
        edits = [SourceTextSpanReplacement.from_offsets(start_offset=del_s, end_offset=del_e, replacement_source='')]
        exit_stmt, = self.guard.body
        if isinstance(exit_stmt, ast.Continue):
            edits.append(SourceTextSpanReplacement.from_offsets(start_offset=iter_s, end_offset=iter_e, replacement_source=authority.formatted(f'{self.decoder.collected(iter_src)}.{self.decoder.present}', iter_s)))
        else:
            if (coll := self.decoder.collection_variable) in authority.bound_names: raise authority.refusal(self.loop, f'`{coll}` is already bound in the function')
            ls = geometry.line_offsets[self.loop.lineno - 1]
            ind = geometry.source[ls:ls + self.loop.col_offset]
            edits.append(SourceTextSpanReplacement.from_offsets(start_offset=ls, end_offset=ls, replacement_source=f'{ind}{coll} = {self.decoder.collected(iter_src)}\n{ind}if {coll}.{self.decoder.absent}:\n{ind}    {authority.source_of(exit_stmt)}\n'))
            edits.append(SourceTextSpanReplacement.from_offsets(start_offset=iter_s, end_offset=iter_e, replacement_source=f'{coll}.{self.decoder.present}'))
        for stmt in self.loop.body[1:]: edits.extend(self.renamed_field_reads(authority, stmt, self.probe))
        return tuple(edits)

@dataclass(frozen=True)
class SingleNodeProbeSite(ProbeSite):
    subject: ast.expr
    field: str
    @staticmethod
    def proved_subject(probe: ast.Compare, authority: OptionalAstFieldAuthority, absent: bool) -> tuple[ast.expr, str] | None:
        match probe:
            case ast.Compare(left=ast.Attribute(value=subject, attr=field), ops=[operator]) if isinstance(operator, ast.Is if absent else ast.IsNot) and authority.proves(subject, field, probe): return (subject, field)
        return None

def _format_if_header(indentation: str, condition: str, line_length: int) -> str:
    if len((single := f'{indentation}if {condition}:')) <= line_length and '\n' not in condition: return single
    parsed = ast.parse(condition, mode='eval').body
    if (formatted := PythonExpressionSourceFormatter(max(20, line_length - len(indentation) - 4)).replacement_source(parsed, line_prefix=indentation)).startswith('(') and formatted.endswith(')'):
        return f'{indentation}if {formatted}:'
    inner_indent = f'{indentation}    '
    return f'{indentation}if (\n{inner_indent}{PythonExpressionSourceFormatter(max(20, line_length - len(inner_indent))).replacement_source(parsed, line_prefix=inner_indent)}\n{indentation}):'

def _negated_guard_source(guard: ast.expr, authority: OptionalAstFieldAuthority) -> str:
    match guard:
        case ast.UnaryOp(op=ast.Not(), operand=inner):
            text = authority.source_of(inner)
            return f'({text})' if isinstance(inner, _WRAP_PARENS_TYPES) else text
        case ast.Compare(left=left, ops=[ast.NotEq()], comparators=[right]): return f'{authority.source_of(left)} == {authority.source_of(right)}'
        case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]): return f'{authority.source_of(left)} != {authority.source_of(right)}'
        case ast.Compare(left=left, ops=[ast.Is()], comparators=[right]): return f'{authority.source_of(left)} is not {authority.source_of(right)}'
        case ast.Compare(left=left, ops=[ast.IsNot()], comparators=[right]): return f'{authority.source_of(left)} is {authority.source_of(right)}'
    text = authority.source_of(guard)
    return f'not ({text})' if isinstance(guard, _WRAP_PARENS_TYPES) else f'not {text}'

@dataclass(frozen=True)
class IfPresentProbeSite(SingleNodeProbeSite):
    statement: ast.If
    guards: tuple[ast.expr, ...]
    post_guards: tuple[ast.expr, ...] = ()
    @classmethod
    def at(cls, probe, authority):
        parent, guards, post_guards, test = authority.parents.get(probe), (), (), probe
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
            idx = next(i for i, v in enumerate(parent.values) if v is probe)
            guards, post_guards, test, parent = tuple(parent.values[:idx]), tuple(parent.values[idx + 1:]), parent, authority.parents.get(parent)
        match parent:
            case ast.If(test=found, orelse=[]) if found is test: pass
            case _: return None
        if (proved := cls.proved_subject(probe, authority, absent=False)) is None: return None
        return cls(authority.decoder, probe, ast.unparse(proved[0]), proved[0], proved[1], parent, guards, post_guards)
    def replacements(self, authority):
        geometry, stmt = authority.geometry, self.statement
        start, end = geometry.required_node_offsets(stmt)
        if not (is_elif := geometry.source.startswith('elif', start)) and not geometry.source.startswith('if', start): raise authority.refusal(stmt, 'an `elif` cannot become a loop')
        if stmt.body[0].lineno == stmt.lineno: raise authority.refusal(stmt, 'the body shares the `if` line')
        for node in authority.escaping_loop_jumps(stmt.body): raise authority.refusal(node, 'the body jumps an enclosing loop')
        _check_no_rebind(authority, self.subject, (stmt,), 'the body rebinds the probed node')
        if geometry.span_contains_comment(SourceTextSpan(start, geometry.line_offsets[stmt.body[0].lineno - 1])): raise authority.refusal(stmt, 'the `if` header holds a comment')
        reads = _attr_reads_in(stmt.body, self.subject, self.field)
        post_reads = _attr_reads_in(self.post_guards, self.subject, self.field)
        decoded = self.decoder.single(authority.source_of(self.subject))
        if not reads and not post_reads:
            ps, pe = geometry.required_node_offsets(self.probe)
            return (SourceTextSpanReplacement.from_offsets(start_offset=ps, end_offset=pe, replacement_source=decoded),)
        if not is_elif and not self.guards and not self.post_guards:
            match stmt.body:
                case [ast.Expr(value=ast.Yield(value=yielded))] if yielded is not None and _same_expression(yielded, self.probe.left):
                    return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f'yield from {decoded}'),)
        name = _check_fresh_present_name(authority, self.decoder, stmt, (stmt,))
        if not is_elif and not self.guards and not self.post_guards:
            _, test_end = geometry.required_node_offsets(stmt.test)
            return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=test_end, replacement_source=f'for {name} in {decoded}'), *(authority.renamed(n, name) for n in reads))
        if any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.end_lineno != n.lineno for n in ast.walk(stmt)): raise authority.refusal(stmt, 'the body holds a multi-line string')
        indentation = geometry.source[geometry.line_offsets[stmt.lineno - 1]:start]
        body_start = geometry.line_offsets[stmt.body[0].lineno - 1]
        body = _rename_attr_reads_in_text(geometry, stmt.body, body_start, geometry.source[body_start:end], self.subject, self.field, name)
        base_indent = f'{indentation}    ' if is_elif else indentation
        extra_levels = int(is_elif) + int(bool(self.guards)) + int(bool(self.post_guards))
        indented = ''.join(f"{'    ' * extra_levels}{line}" if line.strip() else line for line in body.splitlines(keepends=True))
        loop_indent = f'{base_indent}    ' if self.guards else base_indent
        inner = f'{loop_indent}for {name} in {decoded}:\n'
        if self.post_guards: inner += f"{_format_if_header(f'{loop_indent}    ', _render_conjunction(geometry, self.post_guards, self.subject, self.field, name, rename=True), authority.line_length)}\n"
        inner += indented
        if self.guards: inner = f"{_format_if_header(base_indent, _render_conjunction(geometry, self.guards, self.subject, self.field, name, rename=False), authority.line_length)}\n{inner}"
        rewritten = f'else:\n{inner}' if is_elif else inner[len(indentation):]
        if (hdr := '\n'.join(l for l in rewritten.splitlines() if l.lstrip().startswith(('if ', 'else:', 'for ')))) and not authority.fit.fits(indentation, hdr, ''):
            raise authority.refusal(stmt, 'the nested loop overflows the line')
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=rewritten),)

@dataclass(frozen=True)
class SpliceProbeSite(SingleNodeProbeSite):
    expression: ast.IfExp
    starred: bool
    @classmethod
    def at(cls, probe, authority):
        if not isinstance((expr := authority.parents.get(probe)), ast.IfExp) or expr.test is not probe: return None
        if (present := cls.proved_subject(probe, authority, absent=False)) is not None: subject, field, kept, dropped = *present, expr.body, expr.orelse
        elif (absent := cls.proved_subject(probe, authority, absent=True)) is not None: subject, field, kept, dropped = *absent, expr.orelse, expr.body
        else: return None
        match (kept, dropped):
            case [ast.Tuple(elts=[only]), ast.Tuple(elts=[])] if _same_expression(only, probe.left): pass
            case _: return None
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, expr, isinstance(authority.parents.get(expr), ast.Starred))
    node = AliasProperty[ast.AST]('expression')
    def replacements(self, authority):
        decoded = self.decoder.single(authority.source_of(self.subject))
        start, end = authority.geometry.required_node_offsets(authority.parents[self.expression] if self.starred else self.expression)
        if authority.geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.expression, 'the splice holds a comment')
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f'*{decoded}' if self.starred else decoded),)

def _is_pure_fallback(expression: ast.expr) -> bool:
    match expression:
        case ast.Constant() | ast.Name(): return True
        case ast.Attribute(value=inner) | ast.UnaryOp(operand=inner): return _is_pure_fallback(inner)
        case ast.Tuple(elts=items) | ast.List(elts=items) | ast.Set(elts=items): return all(_is_pure_fallback(i) for i in items)
        case ast.Dict(keys=keys, values=values): return all(k is not None and _is_pure_fallback(k) and _is_pure_fallback(v) for k, v in zip(keys, values))
        case ast.JoinedStr(values=parts): return all(isinstance(p, ast.Constant) or (isinstance(p, ast.FormattedValue) and _is_pure_fallback(p.value)) for p in parts)
    return False

def _enclosing_block(parent: ast.AST, statement: ast.stmt) -> tuple[list[ast.stmt], int] | None:
    blocks: list[list[ast.stmt]] = []
    match parent:
        case ast.FunctionDef(body=b) | ast.AsyncFunctionDef(body=b) | ast.ClassDef(body=b) | ast.With(body=b) | ast.AsyncWith(body=b) | ast.ExceptHandler(body=b) | ast.match_case(body=b): blocks.append(b)
        case ast.If(body=b, orelse=o) | ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o): blocks.extend((b, o))
        case ast.Try(body=b, orelse=o, finalbody=f): blocks.extend((b, o, f))
    return next(((stmts, idx) for stmts in blocks for idx, cand in enumerate(stmts) if cand is statement), None)

def _statements_after_in_block(parent: ast.AST, statement: ast.stmt) -> tuple[ast.stmt, ...]:
    return () if (located := _enclosing_block(parent, statement)) is None else tuple(located[0][located[1] + 1:])

def _always_terminates_block(statements: Iterable[ast.stmt]) -> bool:
    if not (items := tuple(statements)): return False
    match items[-1]:
        case ast.Return() | ast.Raise(): return True
        case ast.If(body=b, orelse=o) if o: return _always_terminates_block(b) and _always_terminates_block(o)
    return False

def _is_pure_condition(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Name(): return True
        case ast.Attribute(value=inner) | ast.UnaryOp(op=ast.Not(), operand=inner): return _is_pure_condition(inner)
        case ast.Compare(left=left, comparators=comps): return _is_pure_condition(left) and all(_is_pure_condition(c) for c in comps)
    return False

@dataclass(frozen=True)
class EarlyExitAbsentProbeSite(SingleNodeProbeSite):
    statement: ast.If
    tail: tuple[ast.stmt, ...]
    is_loop_continue: bool
    prefix_guards: tuple[ast.expr, ...] = ()
    suffix_guards: tuple[ast.expr, ...] = ()
    anchor = AliasProperty[ast.AST]('statement')
    @classmethod
    def at(cls, probe, authority):
        parent, prefix_g, suffix_g, test = authority.parents.get(probe), (), (), probe
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.Or) and (idx := next((i for i, v in enumerate(parent.values) if v is probe), None)) is not None:
            prefix_g, suffix_g, test, parent = tuple(parent.values[:idx]), tuple(parent.values[idx + 1:]), parent, authority.parents.get(parent)
        match parent:
            case ast.If(test=found, body=body, orelse=[]) if found is test and body: pass
            case _: return None
        if (proved := cls.proved_subject(probe, authority, absent=True)) is None: return None
        subject, field = proved
        if _reads_same_attribute((*body, *prefix_g, *suffix_g), subject, field) or (enclosing := authority.parents.get(parent)) is None or not (tail := _statements_after_in_block(enclosing, parent)) or not _reads_same_attribute(tail, subject, field): return None
        is_loop_continue = isinstance(enclosing, LOOP_STATEMENT_NODES) and len(body) == 1 and isinstance(body[0], ast.Continue)
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, parent, tail, is_loop_continue, prefix_g, suffix_g) if is_loop_continue or (_always_terminates_block(body) and _always_terminates_block(tail)) else None
    def replacements(self, authority):
        geometry, stmt = authority.geometry, self.statement
        name = _check_fresh_present_name(authority, self.decoder, stmt, (stmt, *self.tail))
        start, _ = geometry.required_node_offsets(stmt)
        if not geometry.source.startswith('if', start): raise authority.refusal(stmt, 'an `elif` cannot become a loop')
        if any(authority.escaping_loop_jumps(list(self.tail))): raise authority.refusal(stmt, 'the guarded tail jumps an enclosing loop')
        if not self.is_loop_continue and any(authority.escaping_loop_jumps(stmt.body)): raise authority.refusal(stmt, 'the absent branch jumps an enclosing loop')
        _check_no_rebind(authority, self.subject, self.tail, 'the tail rebinds the probed node')
        for s in self.tail:
            for n in ast.walk(s):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.end_lineno != n.lineno: raise authority.refusal(n, 'the tail holds a multi-line string')
        _, tail_end = geometry.required_node_offsets(self.tail[-1])
        if geometry.span_contains_comment(SourceTextSpan(start, tail_end)): raise authority.refusal(stmt, 'the early-exit region holds a comment')
        indentation = geometry.source[geometry.line_offsets[stmt.lineno - 1]:start]
        tail_line_start = geometry.line_offsets[self.tail[0].lineno - 1]
        tail_source = _rename_attr_reads_in_text(geometry, self.tail, tail_line_start, geometry.source[tail_line_start:tail_end], self.subject, self.field, name)
        extra_indent = '    ' * (1 + bool(self.prefix_guards) + bool(self.suffix_guards))
        indented_tail = ''.join(f'{extra_indent}{l}' if l.strip() else l for l in tail_source.splitlines(keepends=True))
        decoded = self.decoder.single(authority.source_of(self.subject))
        loop_indent = f'{indentation}    ' if self.prefix_guards else indentation
        inner_loop = f"{loop_indent}for {name} in {decoded}:\n{_format_if_header(f'{loop_indent}    ', ' and '.join(_negated_guard_source(g, authority) for g in self.suffix_guards), authority.line_length)}\n{indented_tail}" if self.suffix_guards else f'{loop_indent}for {name} in {decoded}:\n{indented_tail}'
        loop_block = f"{_format_if_header(indentation, ' and '.join(_negated_guard_source(g, authority) for g in self.prefix_guards), authority.line_length)[len(indentation):]}\n{inner_loop}" if self.prefix_guards else inner_loop[len(indentation):]
        if self.is_loop_continue: rewritten = loop_block
        else:
            abs_s = geometry.line_offsets[stmt.body[0].lineno - 1]
            _, abs_e = geometry.required_node_offsets(stmt.body[-1])
            rewritten = f"{loop_block}\n{''.join(l[4:] if l.startswith(f'{indentation}    ') else l for l in geometry.source[abs_s:abs_e].splitlines(keepends=True))}"
        if (hdr := '\n'.join(l for l in loop_block.splitlines() if l.lstrip().startswith(('if ', 'for ')))) and not authority.fit.fits(indentation, hdr, ''):
            raise authority.refusal(stmt, 'the rewritten early-exit loop overflows the line')
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=tail_end, replacement_source=rewritten),)

@dataclass(frozen=True)
class FallbackTernaryProbeSite(SingleNodeProbeSite):
    expression: ast.IfExp
    value_expr: ast.expr
    fallback: ast.expr
    guards: tuple[ast.expr, ...] = ()
    anchor = AliasProperty[ast.AST]('expression')
    @classmethod
    def at(cls, probe, authority):
        parent, guards = authority.parents.get(probe), ()
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And) and parent.values[-1] is probe:
            guards = tuple(parent.values[:-1])
            if not isinstance((expr := authority.parents.get(parent)), ast.IfExp) or expr.test is not parent or (present := cls.proved_subject(probe, authority, absent=False)) is None: return None
            subject, field = present
            if _reads_same_attribute(guards, subject, field): return None
            value_expr, fallback = expr.body, expr.orelse
        else:
            if not isinstance((expr := parent), ast.IfExp) or expr.test is not probe: return None
            if (present := cls.proved_subject(probe, authority, absent=False)) is not None: subject, field, value_expr, fallback = *present, expr.body, expr.orelse
            elif (absent := cls.proved_subject(probe, authority, absent=True)) is not None: subject, field, fallback, value_expr = *absent, expr.body, expr.orelse
            else: return None
        if not _same_expression(value_expr, probe.left) and (not _reads_same_attribute((value_expr,), subject, field) or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(value_expr))): return None
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, expr, value_expr, fallback, guards) if _is_pure_fallback(fallback) and not _reads_same_attribute((fallback,), subject, field) else None
    def replacements(self, authority):
        geometry = authority.geometry
        start, end = geometry.required_node_offsets(self.expression)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.expression, 'the fallback ternary holds a comment')
        decoded = self.decoder.single(authority.source_of(self.subject))
        if self.guards:
            guard_parts = [f'({authority.source_of(g)})' if isinstance(g, _WRAP_PARENS_TYPES) else authority.source_of(g) for g in self.guards]
            decoded = f"({decoded} if {' and '.join(guard_parts)} else ())"
        fallback_src = authority.source_of(self.fallback)
        if _same_expression(self.value_expr, self.probe.left): candidate = f'next(iter({decoded}), {fallback_src})'
        else:
            name = _check_fresh_present_name(authority, self.decoder, self.expression, (self.value_expr,))
            vs, ve = geometry.required_node_offsets(self.value_expr)
            val_src = _rename_attr_reads_in_text(geometry, (self.value_expr,), vs, geometry.source[vs:ve], self.subject, self.field, name)
            candidate = f'next(({val_src} for {name} in {decoded}), {fallback_src})'
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=authority.fit.fitted(candidate, start, end)),)

@dataclass(frozen=True)
class SingleNodeComprehensionFilterProbeSite(SingleNodeProbeSite):
    comprehension_node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp
    clause: ast.comprehension
    clause_index: int
    if_index: int
    condition: ast.expr
    pre_guards: tuple[ast.expr, ...]
    post_guards: tuple[ast.expr, ...]
    anchor = AliasProperty[ast.AST]('comprehension_node')
    @classmethod
    def at(cls, probe, authority):
        parents, condition, pre_g, post_g = authority.parents, probe, (), ()
        parent = parents.get(probe)
        if isinstance(parent, ast.BoolOp) and isinstance(parent.op, ast.And):
            idx = next(i for i, v in enumerate(parent.values) if v is probe)
            pre_g, post_g, condition, parent = tuple(parent.values[:idx]), tuple(parent.values[idx + 1:]), parent, parents.get(parent)
        if not isinstance(parent, ast.comprehension) or not any(c is condition for c in parent.ifs) or not isinstance((comp := parents.get(parent)), (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)) or (proved := cls.proved_subject(probe, authority, absent=False)) is None: return None
        subject, field = proved
        clause_index = next(i for i, g in enumerate(comp.generators) if g is parent)
        if_index = next(i for i, c in enumerate(parent.ifs) if c is condition)
        probed = {p.id for p in ast.walk(subject) if isinstance(p, ast.Name)}
        if any(isinstance(n, ast.Name) and n.id in probed for lc in comp.generators[clause_index + 1:] for n in ast.walk(lc.target)): return None
        downstream: list[ast.AST] = [*post_g, *parent.ifs[if_index + 1:], *comp.generators[clause_index + 1:], *((comp.key, comp.value) if isinstance(comp, ast.DictComp) else (comp.elt,))]
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, comp, parent, clause_index, if_index, condition, pre_g, post_g) if _reads_same_attribute(downstream, subject, field) else None
    def replacements(self, authority):
        geometry = authority.geometry
        name = _check_fresh_present_name(authority, self.decoder, self.probe, (self.comprehension_node,))
        cs, ce = geometry.required_node_offsets(self.comprehension_node)
        if geometry.span_contains_comment(SourceTextSpan(cs, ce)): raise authority.refusal(self.probe, 'the comprehension holds a comment')
        prev_end = geometry.required_node_offsets(self.clause.ifs[self.if_index - 1] if self.if_index else self.clause.iter)[1]
        cond_s, cond_e = geometry.required_node_offsets(self.condition)
        if (sep := re.fullmatch('((?:\\s*\\))*)\\s+if\\s+', geometry.source[prev_end:cond_s])) is None: raise authority.refusal(self.probe, 'the filter is not a bare `if`')
        pieces: list[str] = []
        if self.pre_guards: pieces.append(f'if {_render_conjunction(geometry, self.pre_guards, self.subject, self.field, name, rename=False)}')
        pieces.append(f'for {name} in {self.decoder.single(authority.source_of(self.subject))}')
        if self.post_guards: pieces.append(f'if {_render_conjunction(geometry, self.post_guards, self.subject, self.field, name, rename=True)}')
        edits: list[SourceTextSpanReplacement] = [SourceTextSpanReplacement.from_offsets(start_offset=prev_end + len(sep.group(1)), end_offset=cond_e, replacement_source=' ' + ' '.join(pieces))]
        downstream: list[ast.AST] = [*self.clause.ifs[self.if_index + 1:], *self.comprehension_node.generators[self.clause_index + 1:], *((self.comprehension_node.key, self.comprehension_node.value) if isinstance(self.comprehension_node, ast.DictComp) else (self.comprehension_node.elt,))]
        edits.extend(authority.renamed(n, name) for n in _attr_reads_in(downstream, self.subject, self.field))
        return (authority.fitted_rewrite(self.comprehension_node, edits),)

@dataclass(frozen=True)
class DisjunctiveAbsentProbeSite(SingleNodeProbeSite):
    or_node: ast.BoolOp
    probe_index: int
    rest: tuple[ast.expr, ...]
    anchor = AliasProperty[ast.AST]('or_node')
    @classmethod
    def at(cls, probe, authority):
        if not isinstance((or_node := authority.parents.get(probe)), ast.BoolOp) or not isinstance(or_node.op, ast.Or) or not authority.only_truth_tested(or_node): return None
        idx = next(i for i, v in enumerate(or_node.values) if v is probe)
        if not (rest := tuple(or_node.values[idx + 1:])) or (proved := cls.proved_subject(probe, authority, absent=True)) is None: return None
        subject, field = proved
        if not _reads_same_attribute(rest, subject, field) or any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for p in rest for n in ast.walk(p)): return None
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, or_node, idx, rest)
    def replacements(self, authority):
        geometry = authority.geometry
        name = _check_fresh_present_name(authority, self.decoder, self.probe, self.rest)
        start, probe_end = geometry.required_node_offsets(self.probe)
        _, end = geometry.required_node_offsets(self.rest[-1])
        src = geometry.source
        depth = src[probe_end:end].count('(') - src[probe_end:end].count(')')
        while depth > 0:
            pos = end
            while pos < len(src) and src[pos] in ' \t\r\n': pos += 1
            if pos >= len(src) or src[pos] != ')': raise authority.refusal(self.probe, 'could not balance parentheses in disjunction')
            end, depth = pos + 1, depth - 1
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.probe, 'the disjunction holds a comment')
        rest_s = geometry.required_node_offsets(self.rest[0])[0]
        rest_src = _rename_attr_reads_in_text(geometry, self.rest, rest_s, src[rest_s:geometry.required_node_offsets(self.rest[-1])[1]], self.subject, self.field, name)
        cand = f'all({rest_src} for {name} in {self.decoder.single(authority.source_of(self.subject))})'
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=authority.formatted(cand, start) if '\n' in cand else authority.fit.fitted(cand, start, end)),)

@dataclass(frozen=True)
class PresenceTestProbeSite(SingleNodeProbeSite):
    absent: bool
    @classmethod
    def at(cls, probe, authority):
        if (m := cls.proved_subject(probe, authority, absent=True)) is not None: subject, field, absent = *m, True
        elif (m := cls.proved_subject(probe, authority, absent=False)) is not None: subject, field, absent = *m, False
        else: return None
        return None if cls._downstream_reads_narrowed_field(probe, authority, subject, field, absent) else cls(authority.decoder, probe, ast.unparse(subject), subject, field, absent)
    @staticmethod
    def _downstream_reads_narrowed_field(probe: ast.Compare, authority: OptionalAstFieldAuthority, subject: ast.expr, field: str, absent: bool) -> bool:
        eff_absent, narrows_t, narrows_f = absent, True, True
        for child, parent in authority.ancestors(probe):
            match parent:
                case ast.UnaryOp(op=ast.Not()): eff_absent, narrows_t, narrows_f = not eff_absent, narrows_f, narrows_t
                case ast.BoolOp(op=ast.And(), values=values):
                    if not eff_absent and narrows_t and _reads_same_attribute(values[next(i for i, v in enumerate(values) if v is child) + 1:], subject, field): return True
                    narrows_f = False
                case ast.BoolOp(op=ast.Or(), values=values):
                    if eff_absent and narrows_f and _reads_same_attribute(values[next(i for i, v in enumerate(values) if v is child) + 1:], subject, field): return True
                    narrows_t = False
                case ast.If(test=test, body=b, orelse=o) if test is child:
                    return (not eff_absent and narrows_t and _reads_same_attribute(b, subject, field)) or (eff_absent and narrows_f and (_reads_same_attribute(o, subject, field) or ((enc := authority.parents.get(parent)) is not None and _reads_same_attribute(_statements_after_in_block(enc, parent), subject, field))))
                case ast.IfExp(test=test, body=b, orelse=o) if test is child:
                    return (not eff_absent and narrows_t and _reads_same_attribute((b,), subject, field)) or (eff_absent and narrows_f and _reads_same_attribute((o,), subject, field))
                case ast.comprehension(ifs=ifs) if any(c is child for c in ifs):
                    if not eff_absent and narrows_t and (comp := authority.parents.get(parent)) is not None:
                        rest_nodes: list[ast.AST] = [*ifs[next(i for i, c in enumerate(ifs) if c is child) + 1:], *((comp.key, comp.value) if isinstance(comp, ast.DictComp) else (comp.elt,))]
                        return _reads_same_attribute(rest_nodes, subject, field)
                    return False
                case _: break
        return False
    def replacements(self, authority):
        geometry = authority.geometry
        start, end = geometry.required_node_offsets(self.probe)
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.probe, 'the probe holds a comment')
        decoded = self.decoder.single(authority.source_of(self.subject))
        if self.absent:
            replacement = authority.fit.fitted(f'not {decoded}', start, end)
            if not authority.holds_boolean_operand(self.probe): replacement = f'({replacement})'
        else: replacement = authority.fit.fitted(authority.truth_of(self.probe, decoded), start, end)
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=replacement),)

@dataclass(frozen=True)
class PairedProbeSite(SingleNodeProbeSite):
    first: ast.expr
    second: ast.expr
    joined: str
    adjacent_pair: bool = True
    anchor = AliasProperty[ast.AST]('first')
    @classmethod
    def at(cls, probe, authority):
        match (parent := authority.parents.get(probe)):
            case ast.BoolOp(op=ast.And() | ast.Or() as op, values=values):
                absent = isinstance(op, ast.And)
                return cls.adjacent(authority, probe, cls.proved_subject(probe, authority, absent=absent), values, probe, 'and' if absent else 'or')
            case ast.IfExp(test=test) if test is probe:
                splice = SpliceProbeSite.at(probe, authority)
                if splice is None or not splice.starred: return None
                match authority.parents.get(authority.parents.get(parent)):
                    case ast.Tuple(elts=items) | ast.List(elts=items) | ast.Set(elts=items) | ast.Call(args=items):
                        return cls.adjacent(authority, probe, (splice.subject, splice.field), items, authority.parents[parent], '*')
        return None
    @classmethod
    def adjacent(cls, authority: OptionalAstFieldAuthority, probe: ast.Compare, proved: tuple[ast.expr, str] | None, items: list[ast.expr], item: ast.AST, joined: str) -> Self | None:
        if proved is None: return None
        subject, field = proved
        first_field, second_field = authority.decoder.paired_fields
        index = next(i for i, v in enumerate(items) if v is item)
        wanted = second_field if field == first_field else first_field
        partner_index: int | None = None
        for cand_idx in (range(index + 1, len(items)) if field == first_field else range(index - 1, -1, -1)):
            if joined == '*' and abs(cand_idx - index) != 1: break
            p = items[cand_idx]
            pp = p.value.test if isinstance(p, ast.Starred) and isinstance(p.value, ast.IfExp) else p
            match pp:
                case ast.Compare(left=ast.Attribute(value=other, attr=of), ops=[op]) if of == wanted and _same_expression(other, subject) and type(op) is type(probe.ops[0]) and _none_probe(pp):
                    lo, hi = (index, cand_idx) if index < cand_idx else (cand_idx, index)
                    if all(_is_pure_condition(items[m]) for m in range(lo + 1, hi)):
                        partner_index = cand_idx
                        break
        if partner_index is None: return None
        partner = items[partner_index]
        pp = partner.value.test if isinstance(partner, ast.Starred) and isinstance(partner.value, ast.IfExp) else partner
        if joined == '*' and SpliceProbeSite.at(pp, authority) is None: return None
        first, second = (item, partner) if index < partner_index else (partner, item)
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, first, second, joined, abs(partner_index - index) == 1)
    def replacements(self, authority):
        geometry, decoded, boolean = authority.geometry, self.decoder.single(authority.source_of(self.subject)), authority.parents[self.first]
        if not self.adjacent_pair and isinstance(boolean, ast.BoolOp):
            fs, fe = geometry.required_node_offsets(self.first)
            if geometry.span_contains_comment(SourceTextSpan(fs, fe)): raise authority.refusal(self.probe, 'the pair holds a comment')
            return (SourceTextSpanReplacement.from_offsets(start_offset=fs, end_offset=fe, replacement_source=f'not {decoded}' if self.joined == 'and' else authority.truth_of(boolean, decoded)), CollectionProbeSite.dropped_operand(geometry, self.second, boolean))
        start, end = geometry.required_node_offsets(self.first)[0], geometry.required_node_offsets(self.second)[1]
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.probe, 'the pair holds a comment')
        whole = isinstance(boolean, ast.BoolOp) and len(boolean.values) == 2
        if self.joined == '*':
            rep = f'*{decoded}' + (',' if isinstance(boolean, ast.Tuple) and len(boolean.elts) == 2 and not geometry.source[end:].lstrip().startswith(',') else '')
        elif self.joined == 'and':
            rep = f'(not {decoded})' if whole and not authority.holds_boolean_operand(boolean) else f'not {decoded}'
        else: rep = authority.truth_of(boolean, decoded)
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=rep),)

def _paired_normalized_equal(first_nodes: Sequence[ast.AST], second_nodes: Sequence[ast.AST], subject: ast.expr, first_field: str, second_field: str, *, mode: str='exec') -> bool:
    if len(first_nodes) != len(second_nodes): return False
    parse_one = (lambda n: ast.parse(ast.unparse(n), mode='eval').body) if mode == 'eval' else (lambda n: ast.parse(ast.unparse(n)).body[0])
    return [ast.dump(_replace_attribute_in_ast(parse_one(n), subject, first_field, '__nra_paired__')) for n in first_nodes] == [ast.dump(_replace_attribute_in_ast(parse_one(n), subject, second_field, '__nra_paired__')) for n in second_nodes]

@dataclass(frozen=True)
class PairedIfPresentProbeSite(SingleNodeProbeSite):
    first_stmt: ast.If
    second_stmt: ast.If
    first_field: str
    second_field: str
    anchor = AliasProperty[ast.AST]('first_stmt')
    @classmethod
    def at(cls, probe, authority):
        match (parent := authority.parents.get(probe)):
            case ast.If(test=found, body=body, orelse=[]) if found is probe and body: pass
            case _: return None
        if (proved := cls.proved_subject(probe, authority, absent=False)) is None: return None
        subject, field = proved
        first_field, second_field = authority.decoder.paired_fields
        if (enc := authority.parents.get(parent)) is None or (loc := _enclosing_block(enc, parent)) is None: return None
        stmts, idx = loc
        offset = 1 if field == first_field else -1
        if not 0 <= (pidx := idx + offset) < len(stmts): return None
        partner = stmts[pidx]
        match partner:
            case ast.If(test=ast.Compare(left=ast.Attribute(value=other, attr=of), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]), body=pb, orelse=[]) if of == (second_field if offset == 1 else first_field) and _same_expression(other, subject) and pb: pass
            case _: return None
        first_stmt, second_stmt = (parent, partner) if offset == 1 else (partner, parent)
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, first_stmt, second_stmt, first_field, second_field) if _paired_normalized_equal(first_stmt.body, second_stmt.body, subject, first_field, second_field) else None
    def replacements(self, authority):
        geometry = authority.geometry
        name = _check_fresh_present_name(authority, self.decoder, self.first_stmt, (self.first_stmt, self.second_stmt))
        start, first_end = geometry.required_node_offsets(self.first_stmt)
        _, end = geometry.required_node_offsets(self.second_stmt)
        if not geometry.source.startswith('if', start): raise authority.refusal(self.first_stmt, 'an `elif` cannot become a loop')
        if self.first_stmt.body[0].lineno == self.first_stmt.lineno: raise authority.refusal(self.first_stmt, 'the body shares the `if` line')
        if any(authority.escaping_loop_jumps(self.first_stmt.body)): raise authority.refusal(self.first_stmt, 'the body jumps an enclosing loop')
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.first_stmt, 'the paired `if` holds a comment')
        _check_no_rebind(authority, self.subject, (self.first_stmt,), 'the body rebinds the probed node')
        bs = geometry.line_offsets[self.first_stmt.body[0].lineno - 1]
        body_src = _rename_attr_reads_in_text(geometry, self.first_stmt.body, bs, geometry.source[bs:first_end], self.subject, self.first_field, name)
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f'for {name} in {self.decoder.single(authority.source_of(self.subject))}:\n{body_src}'),)

@dataclass(frozen=True)
class PairedAnyPresentProbeSite(SingleNodeProbeSite):
    first_branch: ast.BoolOp
    second_branch: ast.BoolOp
    first_field: str
    second_field: str
    anchor = AliasProperty[ast.AST]('first_branch')
    @classmethod
    def at(cls, probe, authority):
        if not isinstance((and_n := authority.parents.get(probe)), ast.BoolOp) or not isinstance(and_n.op, ast.And) or len(and_n.values) < 2 or and_n.values[0] is not probe or not isinstance((or_n := authority.parents.get(and_n)), ast.BoolOp) or not isinstance(or_n.op, ast.Or) or (proved := cls.proved_subject(probe, authority, absent=False)) is None: return None
        subject, field = proved
        first_field, second_field = authority.decoder.paired_fields
        idx = next(i for i, v in enumerate(or_n.values) if v is and_n)
        offset = 1 if field == first_field else -1
        if not 0 <= (pidx := idx + offset) < len(or_n.values): return None
        partner = or_n.values[pidx]
        match partner:
            case ast.BoolOp(op=ast.And(), values=[ast.Compare(left=ast.Attribute(value=other, attr=of), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]), *pr]) if pr and of == (second_field if offset == 1 else first_field) and _same_expression(other, subject): pass
            case _: return None
        fb, sb = (and_n, partner) if offset == 1 else (partner, and_n)
        return cls(authority.decoder, probe, ast.unparse(subject), subject, field, fb, sb, first_field, second_field) if _paired_normalized_equal(fb.values[1:], sb.values[1:], subject, first_field, second_field, mode='eval') else None
    def replacements(self, authority):
        geometry = authority.geometry
        name = _check_fresh_present_name(authority, self.decoder, self.first_branch, (self.first_branch, self.second_branch))
        start, close_first = geometry.required_node_offsets(self.first_branch)
        sec_s, end = geometry.required_node_offsets(self.second_branch)
        src = geometry.source
        open_idx = start - 1
        while open_idx >= 0 and src[open_idx] in ' \t': open_idx -= 1
        if open_idx >= 0 and src[open_idx] == '(':
            pc = close_first
            while pc < len(src) and src[pc] in ' \t\n': pc += 1
            if pc < len(src) and src[pc] == ')': start = open_idx
        close_idx, sec_open = end, sec_s - 1
        while close_idx < len(src) and src[close_idx] in ' \t\n': close_idx += 1
        while sec_open >= 0 and src[sec_open] in ' \t\n': sec_open -= 1
        if sec_open >= 0 and src[sec_open] == '(' and close_idx < len(src) and src[close_idx] == ')': end = close_idx + 1
        if geometry.span_contains_comment(SourceTextSpan(start, end)): raise authority.refusal(self.first_branch, 'the paired `or` holds a comment')
        rs = geometry.required_node_offsets(self.first_branch.values[1])[0]
        pred_src = _rename_attr_reads_in_text(geometry, self.first_branch.values[1:], rs, src[rs:geometry.required_node_offsets(self.first_branch.values[-1])[1]], self.subject, self.first_field, name)
        return (SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=authority.fit.fitted(f'any({pred_src} for {name} in {self.decoder.single(authority.source_of(self.subject))})', start, end)),)

class OptionalAstFieldDecoder(ABC, metaclass=AutoRegisterMeta):
    __registry_key__ = DEFAULT_REGISTRY_KEY_ATTRIBUTE
    __key_extractor__ = extract_key_from_class_name
    __registry__: ClassVar[dict[str, type[OptionalAstFieldDecoder]]]
    fields: ClassVar[Mapping[type[ast.AST], str]]
    owners: ClassVar[tuple[type | Callable[..., object], ...]]
    shapes: ClassVar[tuple[type[ProbeSite], ...]] = (IfPresentProbeSite, EarlyExitAbsentProbeSite, SpliceProbeSite, FallbackTernaryProbeSite, SingleNodeComprehensionFilterProbeSite, DisjunctiveAbsentProbeSite, PresenceTestProbeSite)
    @classmethod
    def for_field(cls, field: str) -> tuple[type[OptionalAstFieldDecoder], ...]: return tuple(sorted((d for d in cls.__registry__.values() if field in d.field_names()), key=lambda d: 0 if len(d.field_names()) > 1 else 1))
    @classmethod
    def field_names(cls) -> frozenset[str]: return frozenset(cls.fields.values())
    @staticmethod
    def _ast_subclass_names(root: type[ast.AST]) -> frozenset[str]:
        found: set[str] = set()
        stack: list[type[ast.AST]] = [root]
        while stack:
            if (cur := stack.pop()).__name__ not in found:
                found.add(cur.__name__)
                stack.extend(cur.__subclasses__())
        return frozenset(found)
    @classmethod
    def classes_with(cls, field: str) -> frozenset[str]: return frozenset(item for nt, owned in cls.fields.items() if owned == field for item in cls._ast_subclass_names(nt))
    @classmethod
    def collects(cls, collection: ast.Attribute, authority: OptionalAstFieldAuthority) -> bool: return False
    @classmethod
    def collected_classes(cls) -> frozenset[str]: return frozenset()
    @classmethod
    def present_name(cls) -> str: return re.sub('(?<!^)(?=[A-Z])', '_', cls.__name__.removesuffix('Decoder')).lower()
    @classmethod
    def owner_names(cls) -> tuple[str, ...]: return tuple(o.__name__ for o in cls.owners)
    @classmethod
    @abstractmethod
    def single(cls, subject_source: str) -> str: raise NotImplementedError
    @classmethod
    def _is_variadic_arg_filter(cls, iterable: ast.expr, caller: OptionalAstFieldAuthority) -> bool: return False

CollectionDecoder = declare_member('CollectionDecoder', (OptionalAstFieldDecoder,), _annotations={'element_type': 'ClassVar[type[ast.AST]]', 'collection_owner': 'ClassVar[str]', 'present': 'ClassVar[str]', 'absent': 'ClassVar[str]', 'present_field': 'ClassVar[str]', 'present_attributes': 'ClassVar[frozenset[str]]', 'collection_variable': 'ClassVar[str]', 'shapes': 'ClassVar[tuple[type[ProbeSite], ...]]'}, shapes=(*CollectionProbeSite.__subclasses__(), IfPresentProbeSite, EarlyExitAbsentProbeSite, SpliceProbeSite, FallbackTernaryProbeSite, SingleNodeComprehensionFilterProbeSite, DisjunctiveAbsentProbeSite, PresenceTestProbeSite), collected_classes=classmethod(lambda cls: frozenset((cls.element_type.__name__,))), collected=classmethod(lambda cls, iterable_source: f'{cls.collection_owner}.of({iterable_source})'))
KeywordNameDecoder = declare_member('KeywordNameDecoder', (CollectionDecoder,), fields={ast.keyword: 'arg'}, owners=(ast_projection.CallKeyword, *ast_projection.CallKeyword.__subclasses__(), ast_projection.CallKeywords), element_type=ast.keyword, collection_owner='CallKeywords', present='named', absent='splats', present_field='name', present_attributes=frozenset(('arg', 'value', 'node')), collection_variable='keywords', collects=classmethod(lambda cls, collection, authority: collection.attr == 'keywords'), single=classmethod(lambda cls, subject_source: f'CallKeyword.decoded({subject_source}).names'))
_TRY_NODE_NAMES = frozenset(('Try', 'TryStar'))
_IMPORT_NODE_NAMES = frozenset(('Import', 'ImportFrom'))
ExceptHandlerDecoder = declare_member('ExceptHandlerDecoder', (OptionalAstFieldDecoder,), collected_classes=classmethod(lambda cls: frozenset(('ExceptHandler',))), collects=classmethod(lambda cls, c, a: c.attr == 'handlers' and bool((oc := a.classes_of(c.value, c))) and oc <= _TRY_NODE_NAMES))
CaptureNameDecoder = declare_member('CaptureNameDecoder', (ExceptHandlerDecoder,), fields={ast.ExceptHandler: 'name', ast.MatchAs: 'name', ast.MatchStar: 'name', ast.MatchMapping: 'rest'}, owners=(ast_field_decoders.capture_names,), single=classmethod(lambda cls, s: f'capture_names({s})'))

class DeclaredAnnotationDecoder(CollectionDecoder):
    fields = {ast.arg: 'annotation', ast.FunctionDef: 'returns', ast.AsyncFunctionDef: 'returns'}
    owners = (ast_field_decoders.declared_annotations, ast_field_decoders.AnnotatedParameter, ast_field_decoders.ParameterAnnotations)
    element_type = ast.arg
    collection_owner = 'ParameterAnnotations'
    present = 'annotated'
    absent = 'unannotated'
    present_field = 'annotation'
    present_attributes = frozenset(('arg', 'annotation', 'node'))
    collection_variable = 'parameters'
    @classmethod
    def collects(cls, collection, authority):
        match collection:
            case ast.Attribute(attr='posonlyargs' | 'kwonlyargs'): return True
            case ast.Attribute(attr='args', value=ast.Attribute(attr='args')): return True
            case ast.Attribute(attr='args', value=sig): return authority.classes_of(sig, collection) == frozenset(('arguments',))
        return False
    @classmethod
    def single(cls, subject_source: str) -> str: return f'declared_annotations({subject_source})'
    @classmethod
    def _is_variadic_arg_filter(cls, iterable: ast.expr, caller: OptionalAstFieldAuthority) -> bool:
        match iterable:
            case ast.Call(func=ast.Name(id='filter'), args=[ast.Constant(value=None), ast.Tuple(elts=[ast.Attribute(value=o1, attr='vararg' | 'kwarg'), ast.Attribute(value=o2, attr='vararg' | 'kwarg')])], keywords=[]) if _same_expression(o1, o2) and caller.classes_of(o1, iterable) == frozenset(('arguments',)): return True
            case ast.IfExp(test=test, body=ast.Tuple(elts=[ast.Attribute(value=o, attr='vararg' | 'kwarg') as attr]), orelse=ast.Tuple(elts=[])) if (_same_expression(test, attr) or (_none_probe(test) and isinstance(test.ops[0], ast.IsNot) and _same_expression(test.left, attr))) and caller.classes_of(o, iterable) == frozenset(('arguments',)): return True
            case ast.GeneratorExp(elt=ast.Name(id=en), generators=[ast.comprehension(target=ast.Name(id=tn), iter=ast.Tuple(elts=[ast.Attribute(value=o1, attr='vararg' | 'kwarg'), ast.Attribute(value=o2, attr='vararg' | 'kwarg')]), ifs=[ast.Compare(left=ast.Name(id=in_), ops=[ast.IsNot()], comparators=[ast.Constant(value=None)])])]) if en == tn == in_ and _same_expression(o1, o2) and caller.classes_of(o1, iterable) == frozenset(('arguments',)): return True
        return False

VariadicParameterDecoder = declare_member('VariadicParameterDecoder', (OptionalAstFieldDecoder,), fields={ast.arguments: 'vararg'}, paired_fields=('vararg', 'kwarg'), owners=(ast_field_decoders.variadic_parameters,), shapes=(PairedProbeSite, PairedIfPresentProbeSite, PairedAnyPresentProbeSite), field_names=classmethod(lambda cls: frozenset(cls.paired_fields)), classes_with=classmethod(lambda cls, field: frozenset(('arguments',)) if field in cls.paired_fields else frozenset()), single=classmethod(lambda cls, s: f'variadic_parameters({s})'))
VarargParameterDecoder = declare_member('VarargParameterDecoder', (OptionalAstFieldDecoder,), fields={ast.arguments: 'vararg'}, owners=(ast_field_decoders.vararg_parameters,), single=classmethod(lambda cls, s: f'vararg_parameters({s})'))
KwargParameterDecoder = declare_member('KwargParameterDecoder', (OptionalAstFieldDecoder,), fields={ast.arguments: 'kwarg'}, owners=(ast_field_decoders.kwarg_parameters,), single=classmethod(lambda cls, s: f'kwarg_parameters({s})'))
ImportAliasDecoder = declare_member('ImportAliasDecoder', (OptionalAstFieldDecoder,), fields={ast.alias: 'asname'}, owners=(ast_field_decoders.alias_names,), collected_classes=classmethod(lambda cls: frozenset(('alias',))), collects=classmethod(lambda cls, c, a: c.attr == 'names' and bool((oc := a.classes_of(c.value, c))) and oc <= _IMPORT_NODE_NAMES), single=classmethod(lambda cls, s: f'alias_names({s})'))
OptionalValueDecoder = declare_member('OptionalValueDecoder', (OptionalAstFieldDecoder,), fields={ast.Return: 'value', ast.AnnAssign: 'value', ast.Yield: 'value'}, owners=(ast_field_decoders.optional_values,), single=classmethod(lambda cls, s: f'optional_values({s})'))
ImportModuleDecoder = declare_member('ImportModuleDecoder', (OptionalAstFieldDecoder,), fields={ast.ImportFrom: 'module'}, owners=(ast_field_decoders.import_modules,), single=classmethod(lambda cls, s: f'import_modules({s})'))
ExceptionTypeDecoder = declare_member('ExceptionTypeDecoder', (ExceptHandlerDecoder,), fields={ast.ExceptHandler: 'type'}, owners=(ast_field_decoders.exception_types,), single=classmethod(lambda cls, s: f'exception_types({s})'))
MatchGuardDecoder = declare_member('MatchGuardDecoder', (OptionalAstFieldDecoder,), fields={ast.match_case: 'guard'}, owners=(ast_field_decoders.match_guards,), collected_classes=classmethod(lambda cls: frozenset(('match_case',))), collects=classmethod(lambda cls, c, a: c.attr == 'cases' and bool((oc := a.classes_of(c.value, c))) and oc <= frozenset(('Match',))), single=classmethod(lambda cls, s: f'match_guards({s})'))
MatchPatternDecoder = declare_member('MatchPatternDecoder', (OptionalAstFieldDecoder,), fields={ast.MatchAs: 'pattern'}, owners=(ast_field_decoders.match_patterns,), single=classmethod(lambda cls, s: f'match_patterns({s})'))
_LOCATED_AST_BASES: tuple[type[ast.AST], ...] = (ast.stmt, ast.expr, ast.excepthandler, ast.arg, ast.keyword, ast.alias, ast.pattern, ast.type_param)
EndLineDecoder = declare_member('EndLineDecoder', (OptionalAstFieldDecoder,), fields=dict.fromkeys(_LOCATED_AST_BASES, 'end_lineno'), owners=(ast_field_decoders.end_line_numbers,), single=classmethod(lambda cls, s: f'end_line_numbers({s})'))
EndColumnDecoder = declare_member('EndColumnDecoder', (OptionalAstFieldDecoder,), fields=dict.fromkeys(_LOCATED_AST_BASES, 'end_col_offset'), owners=(ast_field_decoders.end_column_offsets,), single=classmethod(lambda cls, s: f'end_column_offsets({s})'))

@dataclass(frozen=True)
class ProjectDecoderOwners:
    snapshot: CodemodSourceSnapshot
    root: str
    @classmethod
    def of(cls, snapshot: CodemodSourceSnapshot, module_name: str) -> Self: return snapshot.derived((cls, (root := module_name.partition('.')[0])), lambda: cls(snapshot, root))
    @property
    def generated_module(self) -> str: return f'{self.root}.{GENERATED_MODULE}'
    @cached_property
    def _partitioned(self) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
        owners_map = {owner.__name__: NativeDeclaration(owner) for d in OptionalAstFieldDecoder.__registry__.values() for owner in d.owners}
        matched: list[tuple[str, str]] = []
        conflicts: list[tuple[str, str]] = []
        for parsed in self.snapshot.parsed_modules:
            if parsed.module_name.partition('.')[0] != self.root: continue
            for stmt in parsed.module.body:
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef)) and (owner := owners_map.get(stmt.name)) is not None:
                    if owner.source_matches(stmt): matched.append((parsed.module_name, stmt.name))
                    else: conflicts.append((stmt.name, f'`{stmt.name}` at {parsed.path}:{stmt.lineno} is not the decoder owner `{owner.qualified_name}` ({inspect.getsourcefile(owner.declaration)}:{inspect.getsourcelines(owner.declaration)[1]}); the same name with a different declaration leaves the routing ambiguous'))
        return (tuple(matched), tuple(conflicts))
    @cached_property
    def top_level_names(self) -> Mapping[str, frozenset[str]]:
        names: dict[str, set[str]] = {}
        for mod, name in self._partitioned[0]: names.setdefault(mod, set()).add(name)
        return {m: frozenset(found) for m, found in names.items()}
    @cached_property
    def declared(self) -> Mapping[str, str]:
        found: dict[str, list[str]] = {}
        for mod, names in self.top_level_names.items():
            if mod != self.generated_module:
                for name in names: found.setdefault(name, []).append(mod)
        return {name: mods[0] for name, mods in found.items() if len(mods) == 1}
    def require_unshadowed(self, names: Iterable[str]) -> None:
        wanted = frozenset(names)
        if (shadows := [msg for name, msg in self._partitioned[1] if name in wanted]): raise NeedsInput('; '.join(shadows), NeededInput.SOURCE_CHANGE)
    @cached_property
    def pending(self) -> tuple[type[OptionalAstFieldDecoder], ...]:
        if not (missing := tuple(d for d in OptionalAstFieldDecoder.__registry__.values() if not all(n in self.declared for n in d.owner_names()))): return ()
        needed = frozenset(f for d in missing for f in d.field_names())
        probed = {n.left.attr for p in self.snapshot.parsed_modules if p.module_name.partition('.')[0] == self.root and 'None' in (src := p.source) and any(f in src for f in needed) for _, n in p.syntax_index.indexed_nodes_of_type(ast.Compare) if _none_probe(n) and n.left.attr in needed}
        return tuple(d for d in missing if probed & d.field_names())
    def generated_path(self) -> str:
        if (pkg := self.snapshot.module_import_graph.unique_source_file_for_module_name(self.root)) is None or not pkg.is_package_init:
            raise NeedsInput(f'`{self.root}` is not a package to generate {GENERATED_MODULE} in', NeededInput.SOURCE_CHANGE)
        return str(Path(pkg.file_path).parent / f'{GENERATED_MODULE}.py')
    @property
    def needs_declaration(self) -> bool: return bool(self.pending) and self.generated_path() not in self.snapshot.sources_by_file_path
    def generated_source(self) -> str:
        self.require_unshadowed(n for d in self.pending for n in d.owner_names())
        body = '\n\n'.join(inspect.getsource(o) for d in self.pending for o in d.owners)
        hdrs = '\n'.join(l for l, u in (('import ast', 'ast.'), ('from abc import ABC, abstractmethod', '(ABC)'), ('from collections.abc import Iterable, Mapping', 'Iterable['), ('from dataclasses import dataclass', '@dataclass')) if u in body)
        return f'"""The one boundary read of each optional ast field (generated by NRA)."""\n\nfrom __future__ import annotations\n\n{hdrs}\n\n\n{body.rstrip()}\n'
    def import_sources_for(self, parsed_module: ParsedModule, names: Iterable[str]) -> tuple[str, ...]:
        names_t = tuple(names)
        self.require_unshadowed(names_t)
        sources: list[str] = []
        for name in names_t:
            if name not in self.top_level_names.get((mod := self.declared.get(name, self.generated_module)), frozenset()):
                raise NeedsInput(f'`{name}` is not declared under `{self.root}`; the recipe declaring {self.generated_module} routes this function', NeededInput.OPERATION)
            if mod != parsed_module.module_name: sources.append(ImportedClassReference(f'{mod}.{name}').import_source)
        return tuple(sources)

@dataclass(frozen=True)
class OptionalAstFieldAuthority(FunctionRewriteAuthority):
    decoder: type[OptionalAstFieldDecoder]
    snapshot: CodemodSourceSnapshot | None = None
    rewrite_name = "Probe routing"
    @cached_property
    def parents(self) -> AstParentIndex: return AstParentIndex.of(self.function)
    @cached_property
    def bound_names(self) -> frozenset[str]: return frozenset(n.id for n in ast.walk(self.function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)) | frozenset(a.arg for a in ast.walk(self.function.args) if isinstance(a, ast.arg))
    def ancestors(self, node: ast.AST) -> Iterator[tuple[ast.AST, ast.AST]]:
        child = node
        while (parent := self.parents.get(child)) is not None:
            yield (child, parent)
            child = parent
    @cached_property
    def _module_ast_aliases(self) -> Mapping[str, frozenset[str]]:
        counts: dict[str, int] = {}
        raw: list[tuple[str, ast.expr]] = []
        for stmt in self.parsed_module.module.body:
            match stmt:
                case ast.TypeAlias(name=ast.Name(id=n), type_params=[], value=v) | ast.AnnAssign(target=ast.Name(id=n), value=ast.expr() as v):
                    counts[n] = counts.get(n, 0) + 1
                    raw.append((n, v))
                case ast.Assign(targets=targets, value=v):
                    for t in targets:
                        if isinstance(t, ast.Name): counts[t.id] = counts.get(t.id, 0) + 1
                    if len(targets) == 1 and isinstance(targets[0], ast.Name): raw.append((targets[0].id, v))
        resolved: dict[str, frozenset[str]] = {}
        while True:
            progressed = False
            for n, v in raw:
                if n not in resolved and counts.get(n, 0) == 1 and (classes := self._ast_classes_with_aliases(v, resolved)):
                    resolved[n] = classes
                    progressed = True
            if not progressed: break
        return resolved
    @staticmethod
    def _ast_classes_with_aliases(annotation: ast.expr, aliases: Mapping[str, frozenset[str]]) -> frozenset[str]:
        match annotation:
            case ast.Attribute(value=ast.Name(id='ast'), attr=name): return frozenset((name,))
            case ast.Name(id=name) if name in aliases: return aliases[name]
            case ast.BinOp(left=l, op=ast.BitOr(), right=r):
                if (lc := OptionalAstFieldAuthority._ast_classes_with_aliases(l, aliases)) and (rc := OptionalAstFieldAuthority._ast_classes_with_aliases(r, aliases)): return lc | rc
            case ast.Tuple(elts=items) if items:
                if all((parts := [OptionalAstFieldAuthority._ast_classes_with_aliases(i, aliases) for i in items])): return frozenset().union(*parts)
        return frozenset()
    def ast_classes(self, annotation: ast.expr) -> frozenset[str]: return self._ast_classes_with_aliases(annotation, self._module_ast_aliases)
    def annotated(self, name: str) -> frozenset[str]:
        for arg in (*self.function.args.posonlyargs, *self.function.args.args, *self.function.args.kwonlyargs):
            if arg.arg == name: return frozenset().union(*map(self.ast_classes, ast_field_decoders.declared_annotations(arg)))
        return frozenset()
    def _match_pattern_ast_classes(self, pattern: ast.pattern, subject: ast.expr, match_subject: ast.expr) -> frozenset[str]:
        def _pat_cls(pat: ast.pattern) -> frozenset[str]:
            match pat:
                case ast.MatchClass(cls=c): return self.ast_classes(c)
                case ast.MatchAs(pattern=ast.pattern() as inner): return _pat_cls(inner)
                case ast.MatchOr(patterns=alts) if alts:
                    if all((parts := [_pat_cls(a) for a in alts])): return frozenset().union(*parts)
            return frozenset()
        if _same_expression(subject, match_subject) and (found := _pat_cls(pattern)): return found
        if isinstance(subject, ast.Name):
            target_name, stack, found_aliases = subject.id, [pattern], []
            while stack:
                match (cur := stack.pop()):
                    case ast.MatchAs(pattern=ast.pattern() as inner, name=alias) if alias == target_name:
                        if not (classes := _pat_cls(inner)): return frozenset()
                        found_aliases.append(classes)
                    case ast.MatchClass(cls=cls_expr, kwd_attrs=attrs, kwd_patterns=pats):
                        oc = self.ast_classes(cls_expr)
                        for an, kp in zip(attrs, pats):
                            match kp:
                                case ast.MatchAs(pattern=None, name=alias) if alias == target_name and an == 'args' and oc and oc <= FUNCTION_CLASSES: found_aliases.append(frozenset(('arguments',)))
                                case _: stack.append(kp)
                        stack.extend(cur.patterns)
                    case _: stack.extend(ast.iter_child_nodes(cur))
            if found_aliases: return frozenset().union(*found_aliases)
        return frozenset()
    def _negated_isinstance_classes(self, test: ast.expr, subject: ast.expr) -> frozenset[str]:
        match test:
            case ast.UnaryOp(op=ast.Not(), operand=ast.Call(func=ast.Name(id='isinstance'), args=[c, cls])) if _same_expression(c, subject): return self.ast_classes(cls)
        return frozenset()
    @staticmethod
    def _rebinds_subject(statements: Iterable[ast.stmt], subject: ast.expr) -> bool:
        names = {n.id for n in ast.walk(subject) if isinstance(n, ast.Name)}
        return bool(names) and any(isinstance(n, ast.Name) and n.id in names and isinstance(n.ctx, (ast.Store, ast.Del)) for s in statements for n in ast.walk(s))
    def _positive_isinstance_classes(self, test: ast.expr, subject: ast.expr) -> frozenset[str]:
        for part in (test.values if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) else (test,)):
            match part:
                case ast.Call(func=ast.Name(id='isinstance'), args=[c, cls]) if _same_expression(c, subject) and (found := self.ast_classes(cls)): return found
        return frozenset()
    def guarded(self, subject: ast.expr, at: ast.AST) -> frozenset[str]:
        for child, parent in self.ancestors(at):
            match parent:
                case ast.BoolOp(op=ast.And(), values=values):
                    for t in values[:next(i for i, v in enumerate(values) if v is child)]:
                        if (found := self._positive_isinstance_classes(t, subject)): return found
                case ast.BoolOp(op=ast.Or(), values=values):
                    for t in values[:next(i for i, v in enumerate(values) if v is child)]:
                        if (found := self._negated_isinstance_classes(t, subject)): return found
                case ast.If(test=t, body=b) if any(s is child for s in b):
                    if (found := self._positive_isinstance_classes(t, subject)): return found
                case ast.match_case(pattern=pat, guard=cg, body=b) if child is cg or any(s is child for s in b):
                    if isinstance((mn := self.parents.get(parent)), ast.Match) and (found := self._match_pattern_ast_classes(pat, subject, mn.subject)): return found
                case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                    for gen in (parent.generators[:next(i for i, g in enumerate(parent.generators) if g is child)] if isinstance(child, ast.comprehension) else parent.generators):
                        for ci in gen.ifs:
                            if (found := self._positive_isinstance_classes(ci, subject)): return found
                case ast.comprehension(ifs=ifs) if any(ci is child for ci in ifs):
                    for ci in ifs[:next(i for i, ci in enumerate(ifs) if ci is child)]:
                        if (found := self._positive_isinstance_classes(ci, subject)): return found
            if isinstance(child, ast.stmt) and (located := _enclosing_block(parent, child)) is not None:
                block, stmt_idx = located
                for offset, earlier in enumerate(reversed(block[:stmt_idx])):
                    if self._rebinds_subject(block[stmt_idx - offset:stmt_idx], subject): break
                    match earlier:
                        case ast.Assert(test=at_):
                            if (found := self._positive_isinstance_classes(at_, subject)): return found
                        case ast.If(test=gt, body=eb, orelse=[]) if eb and isinstance(eb[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                            for part in (gt.values if isinstance(gt, ast.BoolOp) and isinstance(gt.op, ast.Or) else (gt,)):
                                if (found := self._negated_isinstance_classes(part, subject)): return found
        return frozenset()
    def _iterated_source(self, target: ast.expr, iterable: ast.expr, name: str) -> ast.expr | None:
        match (target, iterable):
            case [ast.Name(id=b), _] if b == name: return iterable
            case [ast.Tuple(elts=[_, ast.Name(id=b)]), ast.Call(func=ast.Name(id='enumerate'), args=[inner, *_])] if b == name: return inner
        return None
    def _iterable_ast_classes(self, iterable: ast.expr, at: ast.AST, seen: frozenset[str]) -> frozenset[str]:
        if self.iterates_elements(iterable): return self.decoder.collected_classes()
        if (declared := self._declared_iterable_ast_classes(iterable)): return declared
        match iterable:
            case ast.Call(func=ast.Name(id='reversed' | 'tuple' | 'list'), args=[inner], keywords=[]): return self._iterable_ast_classes(inner, at, seen)
            case ast.Name(id=vn) if (found := self._annotated_collection_classes(vn)): return found
            case ast.Tuple(elts=items) if items:
                combined: set[str] = set()
                for item in items:
                    if not (part := (self._iterable_ast_classes(item.value, at, seen) if isinstance(item, ast.Starred) else self.classes_of(item, at, seen))): return frozenset()
                    combined.update(part)
                return frozenset(combined)
        return frozenset()
    def _indexed_iterated_classes(self, target: ast.expr, iterable: ast.expr, name: str) -> frozenset[str]:
        match (target, iterable):
            case [ast.Tuple(elts=[_, ast.Name(id=b)]), ast.Call(func=ast.Attribute(attr='indexed_nodes_of_type'), args=[ce], keywords=[])] if b == name: return self.ast_classes(ce)
        return frozenset()
    def iterated(self, name: str, at: ast.AST, seen: frozenset[str]=frozenset()) -> frozenset[str]:
        for child, parent in self.ancestors(at):
            match parent:
                case ast.For(target=t, iter=it) if child is not it:
                    if (indexed := self._indexed_iterated_classes(t, it, name)): return indexed
                    if (src := self._iterated_source(t, it, name)) is not None and (found := self._iterable_ast_classes(src, parent, seen)): return found
                case ast.ListComp() | ast.SetComp() | ast.GeneratorExp() | ast.DictComp():
                    for g in parent.generators:
                        if (indexed := self._indexed_iterated_classes(g.target, g.iter, name)): return indexed
                        if (src := self._iterated_source(g.target, g.iter, name)) is not None and (found := self._iterable_ast_classes(src, g, seen)): return found
        return frozenset()
    def _bound_ast_classes(self, name: str, seen: frozenset[str]) -> frozenset[str]:
        if name in seen or (name in {a.arg for a in ast.walk(self.function.args) if isinstance(a, ast.arg)} and not self.annotated(name)): return frozenset()
        if not (bindings := [n for n in ast.walk(self.function) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)]): return frozenset()
        next_seen, proved = seen | {name}, set(self.annotated(name))
        for binding in bindings:
            found: frozenset[str] = frozenset()
            match self.parents.get(binding):
                case ast.AnnAssign(target=t, annotation=ann, value=val) as a if t is binding: found = self.ast_classes(ann) or (self.classes_of(val, a, next_seen) if isinstance(val, ast.expr) else frozenset())
                case ast.Assign(targets=[t], value=val) as a if t is binding: found = self.classes_of(val, a, next_seen)
                case ast.NamedExpr(target=t, value=val) as e if t is binding: found = self.classes_of(val, e, next_seen)
            if not found: return frozenset()
            proved.update(found)
        return frozenset(proved)
    def _declared_ast_classes(self, subject: ast.expr) -> frozenset[str]: return frozenset() if self.snapshot is None else self._ast_classes_from_declared(ProbeOwnerResolver.of(self.parsed_module).builder.path_of(subject).declared(self.snapshot.declared_receiver_typing))
    def _declared_iterable_ast_classes(self, iterable: ast.expr) -> frozenset[str]:
        if self.snapshot is None: return frozenset()
        path = ProbeOwnerResolver.of(self.parsed_module).builder.path_of(iterable)
        return self._ast_classes_from_declared(ReceiverPath(path.root, (*path.steps, ElementStep())).declared(self.snapshot.declared_receiver_typing))
    @staticmethod
    def _ast_classes_from_declared(declared: object) -> frozenset[str]:
        if not isinstance(declared, DeclaredInstance) or not declared.symbols or not all(s.startswith(('ast.', '_ast.')) for s in declared.symbols): return frozenset()
        return frozenset(s.split('.', 1)[1] for s in declared.symbols)
    def classes_of(self, subject: ast.expr, at: ast.AST, _seen: frozenset[str]=frozenset()) -> frozenset[str]:
        if (guarded := self.guarded(subject, at)): return guarded
        match subject:
            case ast.Name(id=name): return self.annotated(name) or self.iterated(name, at, _seen) or self._bound_ast_classes(name, _seen) or self._declared_ast_classes(subject)
            case ast.Attribute(value=owner, attr='args'):
                if (oc := self.classes_of(owner, at, _seen)) == frozenset(('arguments',)): return oc
                if oc and oc <= FUNCTION_CLASSES: return frozenset(('arguments',))
            case ast.Call(func=ast.Name(id='next'), args=[ast.GeneratorExp(elt=elt) as gen], keywords=[]) if (found := self.classes_of(elt, gen, _seen)): return found
            case ast.Call(func=ast.Name(id='as_ast') | ast.Attribute(attr='as_ast'), args=[_, ce], keywords=[]) if (found := self.ast_classes(ce)): return found
            case ast.Subscript(value=seq) if (found := self._iterable_ast_classes(seq, at, _seen)): return found
        return self._declared_ast_classes(subject)
    def proves(self, subject: ast.expr, field: str, at: ast.AST) -> bool: return bool((classes := self.classes_of(subject, at))) and classes <= self.decoder.classes_with(field)
    def _match_bound_collection(self, name: str, at: ast.AST) -> bool:
        if not (collected := self.decoder.collected_classes()): return False
        attr_owners = {'names': (_IMPORT_NODE_NAMES, 'alias'), 'handlers': (_TRY_NODE_NAMES, 'ExceptHandler'), 'keywords': (frozenset(('Call',)), 'keyword'), 'cases': (frozenset(('Match',)), 'match_case')}
        for child, parent in self.ancestors(at):
            match parent:
                case ast.match_case(pattern=pat, guard=cg, body=b) if child is cg or any(s is child for s in b):
                    stack: list[ast.AST] = [pat]
                    while stack:
                        match (cur := stack.pop()):
                            case ast.MatchClass(cls=ce, kwd_attrs=attrs, kwd_patterns=pats):
                                oc = self.ast_classes(ce)
                                for an, kp in zip(attrs, pats):
                                    exp = attr_owners.get(an)
                                    match kp:
                                        case ast.MatchAs(pattern=None, name=alias) if alias == name and exp is not None and oc and oc <= exp[0] and frozenset((exp[1],)) <= collected: return True
                                        case _: stack.append(kp)
                                stack.extend(cur.patterns)
                            case _: stack.extend(ast.iter_child_nodes(cur))
        return False
    def iterates_elements(self, iterable: ast.expr) -> bool:
        collected = self.decoder.collected_classes()
        match iterable:
            case ast.Attribute(): return self.decoder.collects(iterable, self) or bool(collected and (d := self._declared_iterable_ast_classes(iterable)) and d <= collected)
            case ast.Tuple(elts=items) if items: return all(isinstance(i, ast.Starred) and self.iterates_elements(i.value) for i in items)
            case ast.BinOp(left=l, op=ast.Add(), right=r): return self.iterates_elements(l) and self.iterates_elements(r)
            case ast.Call(func=ast.Name(id='tuple' | 'list' | 'reversed'), args=[only], keywords=[]): return self.iterates_elements(only)
            case ast.Call(func=ast.Name(id='variadic_parameters'), args=[arg], keywords=[]) if self.decoder is DeclaredAnnotationDecoder and self.classes_of(arg, iterable) == frozenset(('arguments',)): return True
            case _ if self.decoder._is_variadic_arg_filter(iterable, self): return True
            case ast.Name(id=name): return self.annotated_collection(name) or self.bound_collection(name) or self._match_bound_collection(name, iterable) or bool(collected and (d := self._declared_iterable_ast_classes(iterable)) and d <= collected)
        return False
    def _annotated_collection_classes(self, name: str) -> frozenset[str]:
        for arg in (*self.function.args.posonlyargs, *self.function.args.args, *self.function.args.kwonlyargs):
            if arg.arg != name: continue
            for ann in ast_field_decoders.declared_annotations(arg):
                match ann:
                    case ast.Subscript(slice=ast.Tuple(elts=[elem, ast.Constant(value=val)])) if val is ... and (found := self.ast_classes(elem)): return found
                    case ast.Subscript(slice=elem) if not isinstance(elem, ast.Tuple) and (found := self.ast_classes(elem)): return found
        return frozenset()
    def annotated_collection(self, name: str) -> bool:
        if not (classes := self.decoder.collected_classes()): return False
        if (declared := self._annotated_collection_classes(name)) and declared <= classes: return True
        return any(arg.arg == name and any(re.search(f'\\bast\\.{el}\\b', ast.unparse(ann)) for el in classes for ann in ast_field_decoders.declared_annotations(arg)) for arg in (*self.function.args.posonlyargs, *self.function.args.args, *self.function.args.kwonlyargs))
    def bound_collection(self, name: str) -> bool:
        if len((bindings := [n for n in ast.walk(self.function) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)])) != 1: return False
        match self.parents.get(bindings[0]):
            case ast.Assign(targets=[t], value=v) if t is bindings[0]: return self.iterates_elements(v)
        return False
    def escaping_loop_jumps(self, body: list[ast.stmt]) -> Iterator[ast.AST]:
        def _walk(node: ast.AST) -> Iterator[ast.AST]:
            match node:
                case ast.Break() | ast.Continue(): yield node
                case ast.For(orelse=o) | ast.AsyncFor(orelse=o) | ast.While(orelse=o):
                    for part in o: yield from _walk(part)
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.Lambda() | ast.ClassDef(): pass
                case _:
                    for child in ast.iter_child_nodes(node): yield from _walk(child)
        for stmt in body: yield from _walk(stmt)
    def holds_boolean_operand(self, node: ast.AST) -> bool: return isinstance((p := self.parents.get(node)), ast.Assign | ast.AnnAssign | ast.Return | ast.If | ast.While | ast.Assert | ast.BoolOp | ast.comprehension | ast.keyword | ast.Expr) or (isinstance(p, ast.UnaryOp) and isinstance(p.op, ast.Not))
    def only_truth_tested(self, node: ast.AST) -> bool:
        match (parent := self.parents.get(node)):
            case ast.If(test=t) | ast.While(test=t) | ast.Assert(test=t) | ast.IfExp(test=t): return t is node
            case ast.comprehension(ifs=ifs): return any(c is node for c in ifs)
            case ast.UnaryOp(op=ast.Not()): return True
            case ast.BoolOp(): return self.only_truth_tested(parent)
            case ast.GeneratorExp(elt=elt) if elt is node:
                return isinstance((call := self.parents.get(parent)), ast.Call) and isinstance(call.func, ast.Name) and call.func.id in ('all', 'any') and len(call.args) == 1 and call.args[0] is parent and not call.keywords
            case ast.Call(func=ast.Name(id='bool'), args=[only], keywords=[]) if only is node: return True
        return False
    def truth_of(self, node: ast.AST, collection: str) -> str: return collection if self.only_truth_tested(node) else f'bool({collection})'
    def renamed(self, node: ast.AST, name: str) -> SourceTextSpanReplacement:
        s, e = self.geometry.required_node_offsets(node)
        return SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=name)
    def fitted_rewrite(self, node: ast.AST, edits: Iterable[SourceTextSpanReplacement]) -> SourceTextSpanReplacement:
        start, end = self.geometry.required_node_offsets(node)
        rewritten = self.geometry.source[start:end]
        for edit in sorted(edits, key=lambda i: i.start_offset, reverse=True): rewritten = rewritten[:edit.start_offset - start] + edit.replacement_source + rewritten[edit.end_offset - start:]
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=self.formatted(rewritten, start) if '\n' in rewritten else self.fit.fitted(rewritten, start, end))
    def formatted(self, expression: str, start: int) -> str:
        if '\n' not in expression: return expression
        ls = self.geometry.line_offsets[self.geometry.line_number_for_offset(start) - 1]
        prefix = self.geometry.source[ls:start]
        ind = prefix[:len(prefix) - len(prefix.lstrip())]
        return PythonExpressionSourceFormatter(self.line_length - (len(prefix) - len(ind))).replacement_source(ast.parse(expression.strip(), mode='eval').body, line_prefix=ind)
    def source_of(self, node: ast.AST) -> str:
        s, e = self.geometry.required_node_offsets(node)
        return self.geometry.source[s:e]
    def refusal(self, node: ast.AST, reason: str) -> NeedsInput: return handback(self.parsed_module, node, reason)
    def sites(self) -> tuple[tuple[ast.Compare, ProbeSite | None], ...]:
        found: list[tuple[ast.Compare, ProbeSite | None]] = []
        anchors: set[tuple[type[ProbeSite], int]] = set()
        fields = self.decoder.field_names()
        for probe in (n for n in ast.walk(self.function) if _none_probe(n) and n.left.attr in fields):
            site = next((s for shape in self.decoder.shapes if (s := shape.at(probe, self)) is not None), None)
            if site is not None:
                if (anchor := (type(site), id(site.anchor))) in anchors: continue
                anchors.add(anchor)
            found.append((probe, site))
        return tuple(found)
    def line_span_of(self, replacement: SourceTextSpanReplacement) -> tuple[int, int]: return (self.geometry.line_number_for_offset(replacement.start_offset), self.geometry.line_number_for_offset(max(replacement.start_offset, replacement.end_offset - 1)))
    def resolve_replacements(self) -> tuple[tuple[SourceTextSpanReplacement, ...], dict[int, ValueError]]:
        replacements: list[SourceTextSpanReplacement] = []
        refusals: list[ValueError] = []
        refusals_by_line: dict[int, ValueError] = {}
        for probe, site in self.sites():
            if site is None:
                err = self.refusal(probe, f'`{ast.unparse(probe)}` is in no shape the {self.decoder.__name__} can carry')
                refusals.append(err)
                refusals_by_line.setdefault(probe.lineno, err)
                continue
            try: replacements.extend(site.replacements(self))
            except ValueError as err:
                refusals.append(err)
                refusals_by_line.setdefault(probe.lineno, err)
        if not replacements: raise refusals[0] if refusals else NeedsInput(f"No probe of {', '.join(sorted(self.decoder.field_names()))} for {self.decoder.__name__} in {self.function.name!r}", NeededInput.OPERATION)
        return (tuple(sorted(replacements, key=lambda i: i.start_offset)), refusals_by_line)
    def replacements(self, *, required_lines: Collection[int]=()) -> tuple[SourceTextSpanReplacement, ...]:
        ordered, refusals_by_line = self.resolve_replacements()
        if required_lines:
            spans = tuple(self.line_span_of(i) for i in ordered)
            for line in sorted(set(required_lines)):
                if not any(s <= line <= e for s, e in spans):
                    if line in refusals_by_line: raise refusals_by_line[line]
                    raise NeedsInput(f"No routable probe of {', '.join(sorted(self.decoder.field_names()))} for {self.decoder.__name__} at {self.parsed_module.path}:{line} in {self.function.name!r}", NeededInput.OPERATION)
        return ordered

@dataclass(frozen=True, kw_only=True)
class RouteOptionalAstFieldProbesOperation(SourceReprovedOperation):
    decoder: str
    @property
    def decoder_type(self) -> type[OptionalAstFieldDecoder]: return NeedsInput.require_some(OptionalAstFieldDecoder.__registry__.get(self.decoder), f'Unknown optional ast field decoder {self.decoder!r}', NeededInput.OPERATION)
    def owners(self, snapshot: CodemodSourceSnapshot) -> ProjectDecoderOwners:
        _, target, _ = self.target_node_from_context(snapshot)
        return ProjectDecoderOwners.of(snapshot, snapshot.parsed_module_for_source_path(target.file_path).module_name)
    def _authority(self, snapshot: CodemodSourceSnapshot) -> tuple[AstTargetDigest, ParsedModule, OptionalAstFieldAuthority]:
        _, target, node = self.target_node_from_context(snapshot)
        pm = snapshot.parsed_module_for_source_path(target.file_path)
        return (target, pm, OptionalAstFieldAuthority(parsed_module=pm, geometry=SourceTextGeometry(snapshot.sources_by_file_path[target.file_path]), line_length=DeclaredRoot.line_length_for(Path(target.file_path)), declaration=node, decoder=self.decoder_type, snapshot=snapshot))
    def _edits_from_replacements(self, snapshot: CodemodSourceSnapshot, target: AstTargetDigest, pm: ParsedModule, authority: OptionalAstFieldAuthority, replacements: tuple[SourceTextSpanReplacement, ...]) -> tuple[NominalSourceEdit, ...]:
        decoder = self.decoder_type
        used = tuple(n for n in decoder.owner_names() if any(re.search(f'\\b{n}\\b', r.replacement_source) for r in replacements))
        imports = self.owners(snapshot).import_sources_for(pm, used)
        return (authority.geometry.nominal_edit(file_path=target.file_path, replacements=replacements, rationale=self.rationale or f'Route {decoder.__name__} probes in {target.qualname!r}.'), *(m for imp in imports for m in self.required_import_mutations(target.file_path, import_source=imp, default_rationale=f"Import {decoder.__name__}'s owner.")))
    def verify_probe_lines(self, snapshot: CodemodSourceSnapshot, required_lines: Collection[int]) -> tuple[NominalSourceEdit, ...]:
        target, pm, authority = self._authority(snapshot)
        return self._edits_from_replacements(snapshot, target, pm, authority, authority.replacements(required_lines=required_lines))
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        target, pm, authority = self._authority(snapshot)
        return self._edits_from_replacements(snapshot, target, pm, authority, authority.replacements())

@dataclass(frozen=True, kw_only=True)
class DeclareAndRouteOptionalAstFieldProbesOperation(RouteOptionalAstFieldProbesOperation):
    def creation(self, snapshot: CodemodSourceSnapshot) -> SourceFileCreation: return SourceFileCreation.from_operation(self, requested_path=(owners := self.owners(snapshot)).generated_path(), source_index=snapshot.source_index, source=owners.generated_source())
    def source_file_creations(self, context: CodemodSelectorContext) -> tuple[SourceFileCreation, ...]: return () if not self.owners((snapshot := context.execution_snapshot())).needs_declaration else (self.creation(snapshot),)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]: return (self.creation(snapshot), *super().source_edits_from_snapshot(snapshot))

@dataclass(frozen=True)
class RoutedConsumer:
    file_path: str
    symbol: str
    decoder: type[OptionalAstFieldDecoder]
    routed_line_spans: tuple[tuple[int, int], ...] = ()
    routed_offset_spans: tuple[tuple[int, int], ...] = ()
    unrouted_refusals: tuple[tuple[int, ValueError], ...] = ()
    @property
    def key(self) -> tuple[str, str]: return (self.file_path, self.symbol)
    def covers_line(self, line: int) -> bool: return any(s <= line <= e for s, e in self.routed_line_spans)
    def refusal_for_line(self, line: int) -> ValueError | None: return next((err for el, err in self.unrouted_refusals if el == line), None)

@dataclass(frozen=True)
class PendingDecoderMigration:
    owners: ProjectDecoderOwners
    @classmethod
    def of(cls, owners: ProjectDecoderOwners) -> PendingDecoderMigration: return owners.snapshot.derived((cls, owners.root), lambda: cls(owners))
    @cached_property
    def _scan(self) -> tuple[tuple[RoutedConsumer, ...], Mapping[tuple[str, str], tuple[str, ...]]]:
        if not (pending_fields := tuple((d, d.field_names()) for d in self.owners.pending)): return ((), {})
        all_fields = frozenset(f for _, fs in pending_fields for f in fs)
        snapshot = self.owners.snapshot.with_virtual_sources({self.owners.generated_path(): self.owners.generated_source()})
        routes: list[RoutedConsumer] = []
        refusals: dict[tuple[str, str], list[str]] = {}
        paired_first = sorted(pending_fields, key=lambda item: 0 if len(item[1]) > 1 else 1)
        for parsed in sorted(self.owners.snapshot.parsed_modules, key=lambda m: str(m.path)):
            if parsed.module_name.partition('.')[0] != self.owners.root or 'None' not in (src := parsed.source) or not any(f in src for f in all_fields) or not any(_none_probe(n) and n.left.attr in all_fields for _, n in parsed.syntax_index.indexed_nodes_of_type(ast.Compare)): continue
            for qualname, fn in _functions(parsed.module):
                if not (fn_attrs := {n.left.attr for n in ast.walk(fn) if _none_probe(n) and n.left.attr in all_fields}): continue
                claimed: list[tuple[int, int]] = []
                for decoder, fields in paired_first:
                    if not (fn_attrs & fields): continue
                    try:
                        op = _routing(snapshot, str(parsed.path), qualname, decoder)
                        target, pm, authority = op._authority(snapshot)
                        reps, rbl = authority.resolve_replacements()
                        op._edits_from_replacements(snapshot, target, pm, authority, reps)
                    except ValueError as err:
                        refusals.setdefault((str(parsed.path), qualname), []).append(str(err))
                        continue
                    off_spans = tuple((i.start_offset, i.end_offset) for i in reps)
                    if any(s < oe and os < e for s, e in off_spans for os, oe in claimed): continue
                    claimed.extend(off_spans)
                    routes.append(RoutedConsumer(str(parsed.path), qualname, decoder, tuple(authority.line_span_of(i) for i in reps), off_spans, tuple(sorted(rbl.items()))))
        return (tuple(routes), {k: tuple(v) for k, v in refusals.items()})
    @property
    def routes(self) -> tuple[RoutedConsumer, ...]: return self._scan[0]
    def route_for(self, file_path: str, symbol: str, decoder: type[OptionalAstFieldDecoder]) -> RoutedConsumer | None: return next((r for r in self.routes if r.key == (file_path, symbol) and r.decoder is decoder), None)
    def refusal_for(self, file_path: str, symbol: str) -> str:
        if (reasons := self._scan[1].get((file_path, symbol))): return '; '.join(reasons)
        holder = 'no routable consumer' if not self.routes else f'{Path(self.routes[0].file_path).name}:{self.routes[0].symbol}'
        return f'routed by the recipe declaring {self.owners.generated_module} ({holder})'
    def recipe_operations(self, file_path: str, symbol: str) -> tuple[RouteOptionalAstFieldProbesOperation, ...]:
        if not self.routes or self.routes[0].key != (file_path, symbol): return ()
        holder, *rest = self.routes
        return (_routing(self.owners.snapshot, holder.file_path, holder.symbol, holder.decoder, DeclareAndRouteOptionalAstFieldProbesOperation), *(_routing(self.owners.snapshot, c.file_path, c.symbol, c.decoder) for c in rest))

def _routing(snapshot: CodemodSourceSnapshot, file_path: str, symbol: str, decoder: type[OptionalAstFieldDecoder], operation_type: type[RouteOptionalAstFieldProbesOperation]=RouteOptionalAstFieldProbesOperation) -> RouteOptionalAstFieldProbesOperation:
    target_id, = SourceIndexTargetSelector.for_function_or_method(file_path, symbol).target_ids(snapshot)
    return operation_type(target=SourceRewriteTarget(target_id=target_id), decoder=decoder.__name__)

def _functions(module: ast.Module) -> Iterator[tuple[str, FunctionNode]]:
    def _walk(node: ast.AST, prefix: str) -> Iterator[tuple[str, FunctionNode]]:
        for child in ast.iter_child_nodes(node):
            match child:
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                    yield (f'{prefix}{name}', child)
                    yield from _walk(child, f'{prefix}{name}.')
                case ast.ClassDef(name=name): yield from _walk(child, f'{prefix}{name}.')
    yield from _walk(module, '')

class OptionalAstFieldDecoderFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    search_nice = 5
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None: return self.rejected_evaluation('optional ast field routing requires source context', (NeededInput.OPERATION,))
        snapshot = context.execution_snapshot()
        operations: dict[tuple[str, str, str], RouteOptionalAstFieldProbesOperation] = {}
        claimed_spans: dict[str, list[tuple[int, int]]] = {}
        refusals: list[str] = []
        needs: list[NeededInput] = []
        probed_fields: set[str] = set()
        all_evidence_covered = bool(finding.evidence)
        for ev in finding.evidence:
            pm = snapshot.parsed_module_for_source_path(ev.file_path)
            fields = {p.left.attr for p in ast.walk(pm.module) if _none_probe(p) and p.lineno == ev.line}
            probed_fields |= fields
            owners = ProjectDecoderOwners.of(snapshot, pm.module_name)
            evidence_covered = False
            for field_name in sorted(fields):
                for decoder in OptionalAstFieldDecoder.for_field(field_name):
                    try:
                        if decoder in owners.pending and owners.needs_declaration:
                            migration = PendingDecoderMigration.of(owners)
                            if (routed := migration.route_for(ev.file_path, ev.symbol, decoder)) is not None and not routed.covers_line(ev.line):
                                if (le := routed.refusal_for_line(ev.line)) is not None:
                                    refusals.append(str(le))
                                    needs.extend(NeedsInput.needs_of(le))
                                else: refusals.append(f'{decoder.__name__}: no routable probe at {ev.file_path}:{ev.line}')
                                continue
                            if not (migrated := migration.recipe_operations(ev.file_path, ev.symbol)): refusals.append(f'{decoder.__name__}: {migration.refusal_for(ev.file_path, ev.symbol)}')
                            else: evidence_covered = True
                            for op in migrated: operations[op.target.target_id or '', op.decoder, type(op).__name__] = op
                            if evidence_covered: break
                            continue
                        op = _routing(snapshot, ev.file_path, ev.symbol, decoder)
                        edits = op.verify_probe_lines(snapshot, (ev.line,))
                    except ValueError as err:
                        refusals.append(str(err))
                        needs.extend(NeedsInput.needs_of(err))
                        continue
                    op_spans = tuple((r.start_offset, r.end_offset) for edit in edits if isinstance(edit, SourceTextMutation) for r in edit.replacements)
                    file_spans = claimed_spans.setdefault(ev.file_path, [])
                    evidence_covered = True
                    if not any(s < oe and os < e for s, e in op_spans for os, oe in file_spans):
                        file_spans.extend(op_spans)
                        operations[ev.file_path, ev.symbol, decoder.__name__] = op
                    break
            if not evidence_covered: all_evidence_covered = False
        if not operations or not all_evidence_covered:
            registered = sorted({n for d in OptionalAstFieldDecoder.__registry__.values() for n in d.field_names()})
            if not (missing := sorted(probed_fields - set(registered))) and refusals:
                return self.rejected_evaluation('; '.join(refusals), NeededInput.distinct(needs) if needs else (NeededInput.SOURCE_CHANGE,))
            return self.rejected_evaluation(f"needs a decoder for fields {', '.join(missing or sorted(probed_fields)) or 'none'}; registered decoders cover {', '.join(registered)}" + (f" ({'; '.join(refusals)})" if refusals else ''), NeededInput.distinct((*needs, NeededInput.OPERATION)) if refusals else (NeededInput.OPERATION,))
        recipe = RefactorRecipe(recipe_id=f'{finding.stable_id}-route-optional-ast-field', reason="Probes of an optional ast field read the decoder that owns the field's two states instead of testing it for None.")
        for op in operations.values(): recipe = recipe.with_operation(op)
        return self.executable_evaluation(recipe)

__all__ = ('KeywordNameDecoder', 'CaptureNameDecoder', 'DeclareAndRouteOptionalAstFieldProbesOperation', 'DeclaredAnnotationDecoder', 'DisjunctiveAbsentProbeSite', 'EarlyExitAbsentProbeSite', 'EndColumnDecoder', 'EndLineDecoder', 'ExceptionTypeDecoder', 'FallbackTernaryProbeSite', 'ImportAliasDecoder', 'ImportModuleDecoder', 'KwargParameterDecoder', 'MatchGuardDecoder', 'MatchPatternDecoder', 'OptionalAstFieldAuthority', 'OptionalAstFieldDecoder', 'OptionalAstFieldDecoderFindingRecipeSynthesizer', 'OptionalValueDecoder', 'PairedAnyPresentProbeSite', 'PairedIfPresentProbeSite', 'PairedProbeSite', 'PendingDecoderMigration', 'PresenceTestProbeSite', 'ProjectDecoderOwners', 'RouteOptionalAstFieldProbesOperation', 'SingleNodeComprehensionFilterProbeSite', 'VarargParameterDecoder', 'VariadicParameterDecoder')
