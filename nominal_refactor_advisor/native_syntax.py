from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
from dataclasses import dataclass, field
from functools import lru_cache
from tree_sitter import Language, Node, Parser, Query, QueryCursor, Tree
import tree_sitter_python

@lru_cache(maxsize=1)
def _python_language() -> Language: return Language(tree_sitter_python.language())
_PYTHON_QUERIES: dict[str, Query] = {}
_COMMON_PROJECTION_QUERY = '\n(class_definition) @classes\n(function_definition) @functions\n(if_statement) @ifs\n(elif_clause) @elifs\n(call) @calls\n(dictionary) @dictionaries\n(assignment) @assignments\n'

def _python_query(source: str) -> Query:
    if (query := _PYTHON_QUERIES.get(source)) is None:
        query = Query(_python_language(), source)
        _PYTHON_QUERIES[source] = query
    return query
CommonSyntaxCaptures = declare_record('CommonSyntaxCaptures', [('classes', 'tuple[Node, ...]', ()), ('functions', 'tuple[Node, ...]', ()), ('ifs', 'tuple[Node, ...]', ()), ('elifs', 'tuple[Node, ...]', ()), ('calls', 'tuple[Node, ...]', ()), ('dictionaries', 'tuple[Node, ...]', ()), ('assignments', 'tuple[Node, ...]', ())], namespace={'from_mapping': classmethod(lambda cls, raw: cls(classes=raw.get('classes', ()), functions=raw.get('functions', ()), ifs=raw.get('ifs', ()), elifs=raw.get('elifs', ()), calls=raw.get('calls', ()), dictionaries=raw.get('dictionaries', ()), assignments=raw.get('assignments', ())))})

@dataclass(frozen=True)
class NativePythonSyntaxIndex:
    source_bytes: bytes
    tree: Tree
    _captures_by_query: dict[str, dict[str, tuple[Node, ...]]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _statements_by_node: dict[tuple[Node, bool], ast.stmt] = field(default_factory=dict, init=False, repr=False, compare=False)
    _expressions_by_node: dict[Node, ast.expr] = field(default_factory=dict, init=False, repr=False, compare=False)
    _arguments_by_node: dict[Node, ast.arguments] = field(default_factory=dict, init=False, repr=False, compare=False)
    _class_headers_by_node: dict[Node, ast.ClassDef] = field(default_factory=dict, init=False, repr=False, compare=False)
    _function_headers_by_node: dict[Node, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict, init=False, repr=False, compare=False)
    @classmethod
    def from_source(cls, source: str) -> NativePythonSyntaxIndex: return cls(source_bytes=(source_bytes := source.encode('utf-8')), tree=Parser(_python_language()).parse(source_bytes))
    @property
    def is_complete(self) -> bool: return not self.tree.root_node.has_error
    def captures(self, query_source: str) -> dict[str, tuple[Node, ...]]:
        if (cached := self._captures_by_query.get(query_source)) is not None: return cached
        frozen = {name: tuple(nodes) for name, nodes in QueryCursor(_python_query(query_source)).captures(self.tree.root_node).items()}
        self._captures_by_query[query_source] = frozen
        return frozen
    def common_captures(self) -> CommonSyntaxCaptures: return CommonSyntaxCaptures.from_mapping(self.captures(_COMMON_PROJECTION_QUERY))
    def top_level_assignment_statements(self) -> tuple[Node, ...]:
        return tuple(sorted({assignment.parent for assignment in self.common_captures().assignments if assignment.parent is not None and assignment.parent.type == 'expression_statement' and (assignment.parent.parent == self.tree.root_node)}, key=lambda node: (node.start_byte, -node.end_byte)))
    def _top_level_nodes(self, nodes: tuple[Node, ...]) -> tuple[Node, ...]: return tuple(sorted((node for node in nodes if node.parent == self.tree.root_node or (node.parent is not None and node.parent.type == 'decorated_definition' and (node.parent.parent == self.tree.root_node))), key=lambda node: (node.start_byte, -node.end_byte)))
    def top_level_classes(self) -> tuple[Node, ...]: return self._top_level_nodes(self.common_captures().classes)
    def top_level_functions(self) -> tuple[Node, ...]: return self._top_level_nodes(self.common_captures().functions)
    def source_for(self, node: Node) -> bytes: return self.source_bytes[node.start_byte:node.end_byte]
    def decorated_source_for(self, node: Node) -> bytes: return self.source_for(parent) if (parent := node.parent) is not None and parent.type == 'decorated_definition' else self.source_for(node)
    def declared_name(self, node: Node) -> str:
        if (name := node.child_by_field_name('name')) is None: raise ValueError(f'{node.type} has no declared name')
        return self.source_for(name).decode('utf-8')
    def named_scope_nodes(self, node: Node) -> tuple[Node, ...]:
        scopes: list[Node] = []
        current = node.parent
        while current is not None:
            if current.type in {'class_definition', 'function_definition'}: scopes.append(current)
            current = current.parent
        return tuple(reversed(scopes))
    def enclosing_function_nodes(self, node: Node) -> tuple[Node, ...]:
        functions: list[Node] = []
        seen: set[Node] = set()
        current = node.parent
        while current is not None:
            if current.type == 'function_definition' and current not in seen:
                functions.append(current)
                seen.add(current)
            if current.type == 'decorator' and (decorated := current.parent) is not None and (decorated.type == 'decorated_definition') and ((definition := next((child for child in decorated.named_children if child.type == 'function_definition'), None)) is not None) and (definition not in seen):
                functions.append(definition)
                seen.add(definition)
            current = current.parent
        return tuple(functions)
    def nearest_scope_name(self, node: Node, scope_type: str) -> str | None: return next((self.declared_name(scope) for scope in reversed(self.named_scope_nodes(node)) if scope.type == scope_type), None)
    def fully_qualified_function_name(self, node: Node) -> str: return '.'.join((*(self.declared_name(scope) for scope in self.named_scope_nodes(node)), self.declared_name(node)))
    def statement_for(self, node: Node, *, elif_as_if: bool=False) -> ast.stmt:
        if (cached := self._statements_by_node.get((cache_key := (node, elif_as_if)))) is not None: return cached
        source = self.source_for(node).decode('utf-8')
        if elif_as_if and node.type == 'elif_clause': source = 'if' + source.removeprefix('elif')
        if node.start_point.column:
            if not isinstance((wrapper := ast.parse('if True:\n' + ' ' * node.start_point.column + source).body[0]), ast.If): raise TypeError('statement wrapper did not parse as an if block')
            statement = wrapper.body[0]
            ast.increment_lineno(statement, node.start_point.row - 1)
        else:
            statement = ast.parse(source).body[0]
            ast.increment_lineno(statement, node.start_point.row)
        self._statements_by_node[cache_key] = statement
        return statement
    def function_for(self, node: Node) -> ast.FunctionDef | ast.AsyncFunctionDef:
        if not isinstance((statement := self.statement_for(node.parent if node.parent is not None and node.parent.type == 'decorated_definition' else node)), (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise TypeError(f'{node.type} did not parse as a Python function')
        return statement
    def class_for(self, node: Node) -> ast.ClassDef:
        if not isinstance((statement := self.statement_for(node.parent if node.parent is not None and node.parent.type == 'decorated_definition' else node)), ast.ClassDef):
            raise TypeError(f'{node.type} did not parse as a Python class')
        return statement
    def arguments_for(self, node: Node) -> ast.arguments:
        if (cached := self._arguments_by_node.get(node)) is not None: return cached
        if (parameters := node.child_by_field_name('parameters')) is None: raise ValueError('function definition has no parameters')
        if not isinstance((function := ast.parse(f"def _native_signature{self.source_for(parameters).decode('utf-8')}: pass").body[0]), ast.FunctionDef): raise TypeError('function signature did not parse as a function')
        self._arguments_by_node[node] = function.args
        return function.args
    def class_header_for(self, node: Node) -> ast.ClassDef:
        if (cached := self._class_headers_by_node.get(node)) is not None: return cached
        if not isinstance((class_node := self._definition_header_for(node)), ast.ClassDef): raise TypeError('class header did not parse as a class')
        class_node.end_lineno = self._definition_end_lineno(node)
        self._class_headers_by_node[node] = class_node
        return class_node
    def function_header_for(self, node: Node) -> ast.FunctionDef | ast.AsyncFunctionDef:
        if (cached := self._function_headers_by_node.get(node)) is not None: return cached
        if not isinstance((function_node := self._definition_header_for(node)), (ast.FunctionDef, ast.AsyncFunctionDef)): raise TypeError('function header did not parse as a function')
        function_node.end_lineno = self._definition_end_lineno(node)
        self._function_headers_by_node[node] = function_node
        return function_node
    def _definition_header_for(self, node: Node) -> ast.stmt:
        if (body := node.child_by_field_name('body')) is None: raise ValueError(f'{node.type} has no body')
        statement_node = node.parent if node.parent is not None and node.parent.type == 'decorated_definition' else node
        source = f"{self.source_bytes[statement_node.start_byte:body.start_byte].decode('utf-8')}pass"
        if statement_node.start_point.column:
            if not isinstance((wrapper := ast.parse('if True:\n' + ' ' * statement_node.start_point.column + source).body[0]), ast.If) or not wrapper.body:
                raise TypeError('definition header wrapper did not parse as an if block')
            definition = wrapper.body[0]
            ast.increment_lineno(definition, statement_node.start_point.row - 1)
            return definition
        definition = ast.parse(source).body[0]
        ast.increment_lineno(definition, statement_node.start_point.row)
        return definition
    @staticmethod
    def _definition_end_lineno(node: Node) -> int:
        current = node
        while current.children:
            if (child := next((candidate for candidate in reversed(current.children) if candidate.type != 'comment'), None)) is None: break
            current = child
        return current.end_point.row + 1
    @staticmethod
    def direct_enclosing_class(node: Node) -> Node | None:
        if (current := node.parent) is not None and current.type == 'decorated_definition': current = current.parent
        return None if current is None or current.type != 'block' else owner if (owner := current.parent) is not None and owner.type == 'class_definition' else None
    def expression_for(self, node: Node) -> ast.expr:
        if (cached := self._expressions_by_node.get(node)) is not None: return cached
        expression = ast.parse(f"({self.source_for(node).decode('utf-8')})", mode='eval').body
        ast.increment_lineno(expression, node.start_point.row)
        self._expressions_by_node[node] = expression
        return expression
