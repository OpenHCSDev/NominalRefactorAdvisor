"""Classes in a project's installed dependencies that already own registration.

A project that registers its classes by hand may depend on a package whose
class already does it. NRA finds that class from what the package's source
does, never from its name: a metaclass whose creation path stores each class
it creates into a mapping, or a base whose `__init_subclass__` stores each
subclass (`CreatedClassStore`). No package or class is named in NRA.

**Which packages.** The installed distributions whose top-level modules the
scanned project imports, plus any the project declares in its
``pyproject.toml``::

    [tool.nominal-refactor-advisor]
    owner-packages = ["metaclass-registry"]

A declared package counts even when nothing imports it yet. The declaration
is recorded with the file's sha256, so a changed declaration is a different
premise; without the key, only imported packages count. A declared package
that is not installed is reported as a gap, not skipped. "Installed" means
visible to the interpreter running NRA, which reads each module's source and
never imports it.

**Cache.** One distribution's owners depend only on its files, so they are
cached under the distribution's name, version and RECORD sha256, together
with the digest of the source that judged them.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tomllib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cache
from importlib import metadata
from pathlib import Path

from nominal_refactor_advisor.cache_paths import AdvisorCacheLayout
from nominal_refactor_advisor.class_creation_store import CreatedClassStore
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.owner_candidates import (
    OwnerCandidate,
    OwnerCost,
    OwnerReceiptKind,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.source_identity import PACKAGE_INIT_FILE_NAME
from nominal_refactor_advisor.receipts import Receipt
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_location import SourceLocation


_FRAMEWORK_METACLASS_BASES: frozenset[str] = frozenset({"type", "ABCMeta"})
_FRAMEWORK_CLASS_BASES: frozenset[str] = frozenset({"object", "ABC", "Generic", "Protocol"})


def _base_leaf_name(expr: ast.expr) -> str | None:
    match expr:
        case ast.Subscript(value=inner):
            return _base_leaf_name(inner)
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
    return None


def _has_only_framework_bases(node: ast.ClassDef, allowed: frozenset[str]) -> bool:
    for base in node.bases:
        leaf = _base_leaf_name(base)
        if leaf is None or leaf not in allowed:
            return False
    return True


def _is_empty_mapping_expr(expr: ast.expr | None) -> bool:
    match expr:
        case ast.Dict(keys=[]):
            return True
        case ast.Call(func=ast.Name(id="dict"), args=[], keywords=[]):
            return True
    return False


def _allocates_per_class_mapping(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    pos_args = (*func.args.posonlyargs, *func.args.args)
    if not pos_args:
        return False
    receiver = pos_args[0].arg
    namespace = pos_args[3].arg if len(pos_args) >= 4 else ""
    for stmt in ast.walk(func):
        match stmt:
            case ast.Assign(
                targets=[ast.Attribute(value=ast.Name(id=owner))],
                value=value,
            ) if owner == receiver and _is_empty_mapping_expr(value):
                return True
            case ast.Assign(
                targets=[ast.Subscript(value=ast.Name(id=owner))],
                value=value,
            ) if namespace and owner == namespace and _is_empty_mapping_expr(value):
                return True
            case ast.Call(
                func=ast.Name(id="setattr"),
                args=[ast.Name(id=owner), _, value],
            ) if owner == receiver and _is_empty_mapping_expr(value):
                return True
    return False


def _is_reusable_metaclass_owner(node: ast.ClassDef) -> bool:
    """True when a registering metaclass is a reusable per-family owner rather than
    a closed domain metaclass writing into a single hardcoded global registry."""

    if not _has_only_framework_bases(node, _FRAMEWORK_METACLASS_BASES):
        return False
    for stmt in node.body:
        match stmt:
            case ast.FunctionDef(
                name="__new__" | "__init__",
                args=ast.arguments(kwarg=ast.arg()),
            ) | ast.AsyncFunctionDef(
                name="__new__" | "__init__",
                args=ast.arguments(kwarg=ast.arg()),
            ):
                return True
            case ast.FunctionDef(name="__new__" | "__init__", args=args) | ast.AsyncFunctionDef(
                name="__new__" | "__init__", args=args
            ):
                pos_count = len(args.posonlyargs) + len(args.args)
                if pos_count > 4 or args.kwonlyargs:
                    return True
                if _allocates_per_class_mapping(stmt):
                    return True
    return False


def _has_class_or_static_decorator(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in func.decorator_list:
        match dec:
            case ast.Name(id="classmethod" | "staticmethod") | ast.Attribute(
                attr="classmethod" | "staticmethod"
            ):
                return True
    return False


def _is_reusable_subclass_hook_owner(node: ast.ClassDef) -> bool:
    """True when an `__init_subclass__` base is a reusable per-family registration
    owner rather than a closed domain family storing all subclasses in one shared dict."""

    if not _has_only_framework_bases(node, _FRAMEWORK_CLASS_BASES):
        return False
    hook: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for stmt in node.body:
        match stmt:
            case ast.FunctionDef(name="__init_subclass__") | ast.AsyncFunctionDef(
                name="__init_subclass__"
            ):
                hook = stmt
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) if (
                not (name.startswith("__") and name.endswith("__"))
                and not _has_class_or_static_decorator(stmt)
            ):
                return False
    if hook is None:
        return False
    args = hook.args
    extra_pos = max(len(args.posonlyargs) + len(args.args) - 1, 0)
    if extra_pos > len(args.defaults):
        return False
    if any(default is None for default in args.kw_defaults):
        return False
    return _allocates_per_class_mapping(hook)


class RegistrationRole(StrEnum):
    """How an owner registers the classes of its family, with how it is said."""

    receipt_text: str
    finding_text: str
    reusability_predicate: Callable[[ast.ClassDef], bool]

    def __new__(
        cls,
        value: str,
        receipt_text: str,
        finding_text: str,
        reusability_predicate: Callable[[ast.ClassDef], bool],
    ) -> RegistrationRole:
        member = str.__new__(cls, value)
        member._value_ = value
        member.receipt_text = receipt_text
        member.finding_text = finding_text
        member.reusability_predicate = reusability_predicate
        return member

    METACLASS = (
        "metaclass",
        "is a metaclass that stores each class it creates in a mapping",
        "stores each class it creates in a mapping",
        _is_reusable_metaclass_owner,
    )
    """Its `__new__` or `__init__` stores each class it creates."""

    SUBCLASS_HOOK = (
        "subclass_hook",
        "stores each subclass in a mapping from `__init_subclass__`",
        "stores each subclass in a mapping from `__init_subclass__`",
        _is_reusable_subclass_hook_owner,
    )
    """Its `__init_subclass__` stores each subclass."""

    def admits_installed_owner(self, node: ast.ClassDef) -> bool:
        """Whether `node` is a reusable registration owner for this role."""

        return self.reusability_predicate(node)

    @classmethod
    def decoded(cls, value: str) -> RegistrationRole:
        """The member a cache entry wrote by value."""

        return {role.value: role for role in cls}[value]

    @classmethod
    def played(
        cls, stores_created_class: bool, stores_subclass: bool
    ) -> tuple[RegistrationRole, ...]:
        """The roles a class plays, from what its creation path stores."""

        return tuple(
            role
            for role, stores in (
                (cls.METACLASS, stores_created_class),
                (cls.SUBCLASS_HOOK, stores_subclass),
            )
            if stores
        )


@dataclass(frozen=True)
class OwnerPackagesDeclaration:
    """The ``owner-packages`` a project declares. A project without the key
    declares none, so only the packages it imports count."""

    packages: tuple[str, ...] = ()

    @property
    def premise(self) -> str:
        return "owner-packages: not declared"

    @staticmethod
    def declared_for(source: Path) -> OwnerPackagesDeclaration:
        pyproject = DeclaredRoot.nearest_pyproject(source)
        if pyproject is None:
            return OwnerPackagesDeclaration()
        status = pyproject.stat()
        return OwnerPackagesDeclaration.read(
            pyproject, status.st_mtime_ns, status.st_size
        )

    @staticmethod
    @cache
    def read(pyproject: Path, modified_ns: int, size: int) -> OwnerPackagesDeclaration:
        """The declaration in one version of the file; a rewrite is read again."""

        del modified_ns, size
        content = pyproject.read_bytes()
        match tomllib.loads(content.decode()):
            case {"tool": {"nominal-refactor-advisor": {"owner-packages": list(names)}}}:
                return DeclaredOwnerPackages(
                    tuple(sorted({str(name) for name in names})),
                    str(pyproject),
                    hashlib.sha256(content).hexdigest(),
                )
        return OwnerPackagesDeclaration()


@dataclass(frozen=True)
class DeclaredOwnerPackages(OwnerPackagesDeclaration):
    """Owner packages a pyproject declares, recorded with the file's sha256 so a
    changed declaration is a different premise."""

    pyproject: str = ""
    digest: str = ""

    @property
    def premise(self) -> str:
        return (
            f"owner-packages {list(self.packages)} declared in "
            f"{self.pyproject} (sha256 {self.digest[:12]})"
        )


@dataclass(frozen=True)
class InstalledRegistrationOwner:
    """One installed class that registers its family's classes, with its receipt."""

    distribution: str
    version: str
    record_digest: str
    symbol: str
    file_path: str
    line: int
    role: RegistrationRole

    @property
    def receipt(self) -> str:
        return (
            f"`{self.symbol}` ({self.distribution} {self.version}, RECORD sha256 "
            f"{self.record_digest[:12]}) {self.role.receipt_text}, read from "
            f"{self.file_path}:{self.line}"
        )


@dataclass(frozen=True, kw_only=True)
class InstalledOwner(OwnerCandidate):
    """An installed class that already registers its family, as the owner a
    hand-rolled registration would inherit or compose instead (#71). It is
    ranked with the same receipts and softmax as every other owner candidate."""

    installed: InstalledRegistrationOwner

    @property
    def subject(self) -> tuple[str, ...]:
        return (self.installed.symbol,)

    def describe(self) -> str:
        return f"inherit or compose installed {self.installed.receipt}"


@dataclass(frozen=True)
class InstalledDistributionOwners:
    """The registration owners one installed distribution declares."""

    distribution: str
    version: str
    record_digest: str
    owners: tuple[InstalledRegistrationOwner, ...]

    JUDGE_SOURCES = ("class_creation_store.py", "installed_owners.py")

    @staticmethod
    @cache
    def judge_digest() -> str:
        """The digest of the source that decides what an owner is."""

        here = Path(__file__).parent
        digest = hashlib.sha256(f"{sys.version_info[:2]}".encode())
        for name in InstalledDistributionOwners.JUDGE_SOURCES:
            digest.update((here / name).read_bytes())
        return digest.hexdigest()

    @staticmethod
    def cache_dir() -> Path:
        return AdvisorCacheLayout().persistent_cache_home() / "installed-owners"

    @classmethod
    @cache
    def of(cls, distribution_name: str) -> InstalledDistributionOwners:
        """The distribution's owners, from the cache when its files are unchanged.
        Raises `metadata.PackageNotFoundError` when it is not installed."""

        distribution = metadata.distribution(distribution_name)
        record = distribution.read_text("RECORD") or ""
        name = distribution.metadata["Name"]
        version = distribution.version
        record_digest = hashlib.sha256(record.encode()).hexdigest()
        cache_path = cls.cache_dir() / (
            f"{name}-{version}-{record_digest[:16]}-{cls.judge_digest()[:16]}.json"
        )
        if cache_path.is_file():
            return cls.decoded(json.loads(cache_path.read_text()))
        found = cls(
            name,
            version,
            record_digest,
            tuple(cls._owners(distribution, name, version, record_digest)),
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(asdict(found), sort_keys=True))
        return found

    @classmethod
    def decoded(cls, payload: dict[str, object]) -> InstalledDistributionOwners:
        owners = payload["owners"]
        assert isinstance(owners, list)
        return cls(
            str(payload["distribution"]),
            str(payload["version"]),
            str(payload["record_digest"]),
            tuple(
                InstalledRegistrationOwner(
                    **{**owner, "role": RegistrationRole.decoded(owner["role"])}
                )
                for owner in owners
            ),
        )

    @staticmethod
    def _modules(distribution: metadata.Distribution) -> Iterator[tuple[str, Path]]:
        for file in distribution.files or ():
            parts = file.parts
            if (
                file.suffix != ".py"
                or not parts
                or not all(part.isidentifier() for part in (*parts[:-1], file.stem))
            ):
                continue
            if parts == (PACKAGE_INIT_FILE_NAME,):
                continue
            yield (
                PythonModulePathIdentity.import_name_of(file),
                Path(str(distribution.locate_file(file))),
            )

    @classmethod
    def _owners(
        cls,
        distribution: metadata.Distribution,
        name: str,
        version: str,
        record_digest: str,
    ) -> Iterator[InstalledRegistrationOwner]:
        for module_name, path in sorted(cls._modules(distribution)):
            try:
                module = ast.parse(path.read_text(), filename=str(path))
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                continue
            for node in module.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                store = CreatedClassStore.of(node, module)
                for role in RegistrationRole.played(
                    store.stores_created_class(), store.stores_subclass()
                )[:1]:
                    if not role.admits_installed_owner(node):
                        continue
                    yield InstalledRegistrationOwner(
                        name,
                        version,
                        record_digest,
                        f"{module_name}.{node.name}",
                        str(path),
                        node.lineno,
                        role,
                    )


@ScanCache.cached
def _registration_owners_for_key(
    imported_top_levels: frozenset[str],
    pyproject: Path | None,
) -> RegistrationOwners:
    declaration = (
        OwnerPackagesDeclaration()
        if pyproject is None
        else OwnerPackagesDeclaration.declared_for(pyproject)
    )
    by_top_level = _distributions_by_top_level()
    wanted = {
        distribution
        for top_level in imported_top_levels
        for distribution in by_top_level.get(top_level, ())
    }
    declared = declaration.packages
    found: list[InstalledDistributionOwners] = []
    imported: set[str] = set()
    gaps: list[str] = []
    for distribution in sorted(wanted | set(declared)):
        try:
            owners = InstalledDistributionOwners.of(distribution)
        except metadata.PackageNotFoundError:
            if distribution in declared:
                gaps.append(
                    f"`{distribution}` is declared in owner-packages "
                    "but is not installed for the interpreter running NRA "
                    f"({declaration.premise})"
                )
            continue
        found.append(owners)
        if distribution in wanted:
            imported.add(owners.distribution)
    return RegistrationOwners(
        tuple(owner for distribution in found for owner in distribution.owners),
        tuple(f"{item.distribution} {item.version}" for item in found),
        frozenset(imported),
        tuple(gaps),
        declaration,
    )


@dataclass(frozen=True)
class RegistrationOwners:
    """The installed registration owners one scan may compose, and what is missing."""

    owners: tuple[InstalledRegistrationOwner, ...]
    distributions: tuple[str, ...]
    imported: frozenset[str]
    """The distributions the scanned package already imports; a declared one
    it does not import yet is a dependency the move adds."""
    gaps: tuple[str, ...]
    declaration: OwnerPackagesDeclaration

    @classmethod
    def for_scan(
        cls,
        imported_top_levels: Iterable[str],
        source: Path,
    ) -> RegistrationOwners:
        return _registration_owners_for_key(
            frozenset(imported_top_levels),
            DeclaredRoot.nearest_pyproject(source),
        )

    @classmethod
    def for_package(
        cls,
        projections: Iterable[CompactModuleClassHeader],
        module_name: str,
        source: Path,
    ) -> RegistrationOwners:
        """The owners for one scanned module: the top-level modules its package
        imports (the scan's own excluded), and the declaration above ``source``."""

        projections = tuple(projections)
        package = module_name.split(".")[0]
        scanned = {projection.module_name.split(".")[0] for projection in projections}
        return cls.for_scan(
            {
                target.split(".")[0]
                for projection in projections
                if projection.module_name.split(".")[0] == package
                for _local, target in projection.import_aliases
            }
            - scanned,
            source,
        )

    def candidates(
        self,
        besides: frozenset[str],
        roles: tuple[RegistrationRole, ...],
        rewritten: int,
    ) -> tuple[InstalledOwner, ...]:
        """Each installed owner not in ``besides`` as an owner candidate for a
        registration that plays ``roles`` and rewrites ``rewritten`` statements."""

        return tuple(
            InstalledOwner(
                module_name=owner.symbol.rpartition(".")[0],
                receipts=self._receipts(owner, roles),
                cost=OwnerCost(
                    rewritten, int(owner.distribution not in self.imported), 0
                ),
                installed=owner,
            )
            for owner in self.owners
            if owner.symbol not in besides
        )

    def _receipts(
        self, owner: InstalledRegistrationOwner, roles: tuple[RegistrationRole, ...]
    ) -> tuple[Receipt, ...]:
        evidence = (SourceLocation(owner.file_path, owner.line, owner.symbol),)
        imported = owner.distribution in self.imported
        return (
            Receipt(
                OwnerReceiptKind.ALREADY_IMPORTED
                if imported
                else OwnerReceiptKind.IMPORT_ADDED,
                f"{owner.distribution} is "
                + ("already imported" if imported else "declared, not yet imported"),
                evidence,
            ),
            *(
                (
                    Receipt(
                        OwnerReceiptKind.PLAYS_SAME_ROLE,
                        f"registers as a {owner.role.value}, as the local class does",
                        evidence,
                    ),
                )
                if owner.role in roles
                else ()
            ),
        )

    @property
    def premise(self) -> str:
        return self.declaration.premise


@cache
def _distributions_by_top_level() -> dict[str, tuple[str, ...]]:
    return {
        top_level: tuple(sorted(set(names)))
        for top_level, names in metadata.packages_distributions().items()
    }


__all__ = (
    "DeclaredOwnerPackages",
    "InstalledDistributionOwners",
    "InstalledOwner",
    "InstalledRegistrationOwner",
    "OwnerPackagesDeclaration",
    "RegistrationOwners",
    "RegistrationRole",
)
