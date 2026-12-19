"""Command argument declarations shared by codemod execution and static query hints."""
from __future__ import annotations

import argparse
from abc import abstractmethod
from typing import ClassVar

from nominal_refactor_advisor.command_example import CommandExamples

DEFAULT_CLOSURE_MAX_SYMBOLS = 200


def add_shared_codemod_flags(parser: argparse.ArgumentParser, *, suppress_defaults: bool = False) -> None:
    def _default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument("--root", action="append", default=_default([]), help="Source file(s) or directory root(s) to refactor (repeatable; default: .). Automatically widens to enclosing package and repository roots so every caller and importer is verified.")
    parser.add_argument("--with", dest="with_roots", action="append", default=_default([]), metavar="ROOT", help="Additional sibling repository root for read-only cross-repo consumer verification (repeatable; pass --mutate-siblings to also rewrite files inside --with checkouts).")
    parser.add_argument("--mutate-siblings", action="store_true", default=_default(False), help="Opt-in: allow codemods to modify, create, or delete files inside --with sibling roots for lockstep cross-repo migrations (default: --with roots are read-only).")
    parser.add_argument("--read-only-path", dest="read_only_paths", action="append", default=_default([]), metavar="PATH", help="Protect a file or directory tree while keeping it available to proofs (repeatable). An operation touching any protected path is skipped whole under chain --skip-unproved, otherwise it fails before writes.")
    parser.add_argument("--apply", action="store_true", default=_default(False), help="Write the proved edits to disk (default: dry-run simulation)")
    parser.add_argument("--diff", action="store_true", default=_default(False), help="Print unified diff for all created/modified/deleted files")
    parser.add_argument("--json", action="store_true", default=_default(False), help="Emit structured JSON execution report")


def add_annotation_import_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--annotation", default=None, help="Optional replacement type annotation expression")
    parser.add_argument("--add-import", default=None, help="Optional import statement added to files whose annotation is updated")


class CodemodArguments(CommandExamples):
    verb_name: ClassVar[str]
    help_text: ClassVar[str]
    command_prefix = ("nra", "codemod")

    @classmethod
    def configure_example_parser(cls, parser: argparse.ArgumentParser) -> None:
        add_shared_codemod_flags(parser)
        cls.configure_parser(parser)

    @classmethod
    @abstractmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None: ...


class ExtractArguments(CodemodArguments):
    verb_name = "extract"
    help_text = "Extract a symbol dependency closure into a new or existing module (relocates callers cleanly with zero TIME-3 re-export shims by default)"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path")
        parser.add_argument("destination", help="Destination Python module file path")
        parser.add_argument("--roots", action="append", required=True, help="Comma-separated (or repeatable) top-level symbol name(s) to extract")
        parser.add_argument("--stop", action="append", default=[], help="Comma-separated (or repeatable) source symbol name(s) where upward closure stops (destination imports them from source)")
        parser.add_argument("--max-symbols", type=int, default=DEFAULT_CLOSURE_MAX_SYMBOLS, help=f"Maximum symbols allowed in the closure (default: {DEFAULT_CLOSURE_MAX_SYMBOLS})")
        parser.add_argument("--preserve-exports", action="store_true", help="Keep source re-exports (TIME-3 compat mode; default omits shims and rewrites callers)")
        parser.add_argument("--no-prune-source-exports", action="store_true", help="Disable automatic pruning of moved names from the source module's static __all__ when --preserve-exports is not set")
        parser.add_argument("--docstring", default=None, help="Optional module docstring for a newly created destination module")
        parser.add_argument("--wire-package-init", action="store_true", help="Register the destination submodule in its package __init__.py (creating the __init__.py atomically if absent) so import-time registrations fire on package import")
        parser.add_argument("--import-destination-from-source", action="store_true", help="Emit a runtime import of the destination module in the source module so importing the source continues executing destination import-time registrations")
        parser.add_argument("--existing-destination-owner", action="store_true", help="Allow moving registered declarations into an existing runtime-imported destination owner (or a destination that already runtime-imports the source) without adding a reverse import in the source")
        parser.add_argument("--extract-base-below-subclasses", action="store_true", help="Extract a registering base class below concrete subclasses that remain in source (source runtime-imports destination; source subclasses stay loaded via source's own callers/package without upward destination->source imports)")
        parser.add_argument("--registration-anchor", dest="registration_anchors", action="append", default=[], help="Module every importer of the source's package loads (e.g. pkg/__init__.py); it runtime-imports the source so subclasses left there still register. With no other wiring flag it also runtime-imports the destination when moved declarations register at import, once every registry reader is proved to load it first. Repeatable")


def _add_move_string_rewrite_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rewrite-strings",
        action="store_true",
        default=False,
        help="Opt-in: rewrite exact-boundary moved module paths in non-docstring, non-f-string Python string literals across all scanned roots (including --with sibling repos)",
    )
    parser.add_argument(
        "--rewrite-configs",
        action="store_true",
        default=False,
        help="Opt-in: rewrite exact-boundary moved module paths in config files (.toml, .yaml, .yml, .json, .ini, .cfg) across all scanned roots (including --with sibling repos)",
    )


class MoveArguments(CodemodArguments):
    verb_name = "move"
    help_text = "Relocate a whole Python module to a new or existing (--into-existing) path and rewrite all repo importers"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source", help="Source Python module file path")
        parser.add_argument("destination", help="Destination Python module file path")
        parser.add_argument("--into-existing", action="store_true", help="Cut over to an already-existing destination module (e.g. merged external submodule): prove every imported symbol exists there, delete source, and retarget all consumers without overwriting destination")
        _add_move_string_rewrite_flags(parser)


class MovePackageArguments(CodemodArguments):
    verb_name = "move-package"
    help_text = "Relocate an entire Python package directory topologically (upstream-first) to a new or existing (--into-existing) package and rewrite all repo importers"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("source_dir", help="Source Python package directory path")
        parser.add_argument("destination_dir", help="Destination Python package directory path")
        parser.add_argument("--into-existing", action="store_true", help="Cut over every module in source_dir to already-merged counterparts under destination_dir (e.g. external submodule): prove symbol coverage, delete source_dir modules, and retarget all consumers without touching destination_dir")
        _add_move_string_rewrite_flags(parser)


class HoistBaseArguments(CodemodArguments):
    verb_name = "hoist-base"
    help_text = "Hoist a capability base onto a common ancestor and prune redundant direct descendant bases and unused imports"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the common base class")
        parser.add_argument("target_class", help="Qualname of the common base class")
        parser.add_argument("base_file", help="Python file declaring the hoisted capability base")
        parser.add_argument("base_class", help="Qualname of the hoisted capability base")
        parser.add_argument("--prepend", action="store_true", help="Prepend the hoisted base before existing bases on the common ancestor")




class AdoptMixinArguments(CodemodArguments):
    verb_name = "adopt-mixin"
    help_text = "Add a shared mixin base to target classes, wire imports, drop redundant overrides, and prune newly-unused imports atomically"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--base", required=True, help="Mixin base class as `path/to/file.py:Mixin` or `pkg.mod:Mixin`")
        parser.add_argument("--targets", nargs="+", action="extend", required=True, help="Target class(es) adopting the mixin (`file.py:ClassA` or `pkg.mod:ClassA`)")
        parser.add_argument("--drop-method", "--drop-member", dest="drop_methods", action="append", default=[], help="Repeatable/comma-separated redundant method or attribute name(s) to delete from adopters")
        parser.add_argument("--replace-method", "--replace-member", dest="replace_methods", action="append", default=[], help="Repeatable/comma-separated `old:new` replacements: drop `old` on adopters and rewrite proved callers to `new` inherited from `--base`")


class ExtractMixinArguments(CodemodArguments):
    verb_name = "extract-mixin"
    help_text = "Extract members from one class or identical declarations from several classes into a new mixin (in a new or existing module) and make each class compose it, proving C3, every member's owner, dataclass field order (kw_only) and imports"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--members", required=True, action="append", help="Comma-separated members to move; additional --from classes must declare them identically")
        parser.add_argument("--from", dest="sources", required=True, action="append", help="Comma-separated classes (`Class` when unique, `pkg.mod.Class`, `pkg.mod:Class` or `file.py:Class`); the first one's copy becomes the mixin's")
        parser.add_argument("--to", dest="destination", required=True, help="`path/to/module.py:Mixin`; the module is created when it does not exist")
        parser.add_argument("--doc", default="", help="The mixin's one-line docstring: what it owns (default names the selected members)")
        parser.add_argument("--kwargify-callers", action="store_true", help="Rewrite positional constructions of `--from` classes (and their descendants) to explicit keyword arguments before extracting the mixin")
        parser.add_argument("--partial", action="store_true", help="When 3+ `--from` classes are given and some are blocked, execute the largest clean subset (>= 2 classes) and report skipped classes")



class ComposeBasesArguments(CodemodArguments):
    verb_name = "compose-bases"
    help_text = "Declare one class composing a base subset several classes list and put it in each class's bases in the subset's place, proving every MRO lookup unchanged"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--bases", required=True, action="append", help="Comma-separated bases every --from class lists (`Class`, `file.py:Class`, `pkg.mod:Class` or `pkg.mod.Class`)")
        parser.add_argument("--from", dest="sources", required=True, action="append", help="Comma-separated classes listing every --bases class")
        parser.add_argument("--to", dest="destination", required=True, help="`path/to/module.py:Composite`; the module is created when it does not exist")
        parser.add_argument("--doc", default="", help="The composite's one-line docstring: what it is (default names the bases)")
        parser.add_argument("--partial", action="store_true", help="When 3+ `--from` classes are given and some are blocked, rebase the largest clean subset (>= 2 classes) and report skipped classes")


class BindLeadingArgArguments(CodemodArguments):
    verb_name = "bind-leading-arg"
    help_text = "Bind a parameter every family method takes right after its receiver into a copy of the receiver: `h.m(root)` becomes `h.at(root).m()`, and method bodies read `self.root`"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the family base")
        parser.add_argument("target_class", help="Qualname of the family base")
        parser.add_argument("parameter", help="The parameter to bind")


class RenameMemberArguments(CodemodArguments):
    verb_name = "rename-member"
    help_text = "Rename a class member across its family, typed reads, and dataclass constructor kwargs (optionally updating its annotation)"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the class")
        parser.add_argument("target_class", help="Qualname of the declaring class")
        parser.add_argument("member_name", help="Existing member name")
        parser.add_argument("new_name", help="Replacement member name")
        parser.add_argument(
            "--shadow-only",
            action="store_true",
            help="Rename only the subclass family's shadowing member, keeping any ancestor declaration with the old name untouched",
        )
        add_annotation_import_flags(parser)


class RenameParamArguments(CodemodArguments):
    verb_name = "rename-param"
    help_text = "Rename a function or method parameter across its declaration, body, family overrides, and proved keyword call sites (optionally updating its annotation)"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target_file", help="Python file declaring the function or method")
        parser.add_argument("target_qualname", help="Function name or Class.method qualname")
        parser.add_argument("parameter_name", help="Existing parameter name")
        parser.add_argument("new_name", help="Replacement parameter name")
        add_annotation_import_flags(parser)


class ReplacePatternArguments(CodemodArguments):
    verb_name = "replace-pattern"
    help_text = "Structurally match and rewrite an AST expression pattern ($X metavariables) across modules with automatic import insertion and dead-import pruning"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("pattern", help="Python expression template with $VAR metavariables")
        parser.add_argument("replacement", help="Replacement expression template referencing matched $VAR metavariables")
        parser.add_argument("--bound-from", default=None, help="Optional producer expression that the primary $VAR local must be assigned from")
        parser.add_argument("--add-import", default=None, help="Optional import statement added to every modified module")
        parser.add_argument("--no-prune-unused-imports", action="store_true", help="Disable automatic removal of imports whose last module reference was replaced")
        parser.add_argument("--file", action="append", default=[], help="Restrict rewrites to specific Python file(s) (default: all modules under --root)")
        parser.add_argument("--drop-dead-del", action="store_true", help="Remove a `del x` the replacement reads x after, in the same scope, when no original code reads x after it; any other `del` stays (and still refuses)")
