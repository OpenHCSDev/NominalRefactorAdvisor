"""Canonical syntactic primitive-handler census, shared by audit and gate.

This collector never imports or executes the inspected module. Imported names
and aliases are read once from its AST. It is a screening count, not a native
execution proof or a complete dynamic Python name resolver.
"""
from __future__ import annotations

import ast

from nominal_refactor_advisor.audit.measures import MechanismOwners
from nominal_refactor_advisor.foreign_family import FunctionDefinition



