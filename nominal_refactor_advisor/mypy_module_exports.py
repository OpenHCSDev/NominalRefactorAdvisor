"""Lower supplied initial class values to mypy's existing module symbol tables.

Experimental, not connected to submitted compiler inputs. No Python source,
ClassDef, call, receiver or class alias is synthesized. Values are opaque objects:
class-call signatures, members and source birth remain unproved.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

from mypy.nodes import GDEF, MypyFile, SymbolTableNode, Var
from mypy.options import Options
from mypy.plugin import ClassDefContext, Plugin
from mypy.types import Instance

from nominal_refactor_advisor.module_exports import InitialModuleExports


class InitialModuleExportsPlugin(Plugin):
    """Only absent class-valued slots supplied by the initialized module input."""

    def __init__(
        self, options: Options, exports: Sequence[InitialModuleExports]
    ) -> None:
        super().__init__(options)
        self.exports = tuple(exports)

    def set_modules(self, modules: dict[str, MypyFile]) -> None:
        super().set_modules(modules)
        self.modules = modules

    def get_customize_class_mro_hook(
        self, fullname: str
    ) -> Callable[[ClassDefContext], None] | None:
        if fullname == 'builtins.object':
            return self.bind_initial_exports
        return None

    def bind_initial_exports(self, context: ClassDefContext) -> None:
        class_value_type = Instance(context.cls.info, [])
        for exports in self.exports:
            target = self.modules.get(exports.module_name)
            if target is None:
                raise ValueError('Initial module export input has no compiler module')
            for name in exports.computed_names:
                value = exports.member(name)
                if value is None or name in target.names:
                    continue
                if issubclass(type(value.value), type):
                    variable = Var(name, class_value_type)
                    variable._fullname = f'{exports.module_name}.{name}'
                    variable.is_ready = True
                    target.names[name] = SymbolTableNode(GDEF, variable)
