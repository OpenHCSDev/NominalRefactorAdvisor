from __future__ import annotations
from nominal_refactor_advisor.case_root import SemanticRecord
import keyword
import math
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import combinations
from typing import ClassVar, TypeVar
from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.class_index import CompactIndexedClass, DataclassFrozenness
from nominal_refactor_advisor.receipts import KeywordCuredReceipt, Receipt, ReceiptKind, ReorderingReceipt, ScoredByReceipts
from nominal_refactor_advisor.models import DeclaredBasePickMetrics, DefaultSynthesizedBasePick
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix, reserve_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from functools import partial
from nominal_refactor_advisor.models import ConsumerMethodPick, ProductAxisPick
MINIMUM_SHARED_WEIGHT = 1.5
"Declared bound on what is worth a verdict: the shared declarations' own receipts\nmust reach this weight (one method, a valued declaration and an annotation, or\nthree annotations). A lone shared field is not reported at all."

class OwnerReceiptKind(ReceiptKind):
    HOLDS_DECLARATION = ('holds_declaration', 0.5, False)
    ANCESTOR_OF_BOTH = ('ancestor_of_both', 1.0, False)
    SERVES_CONSUMER = ('serves_consumer', 0.25, False)
    ALREADY_IMPORTED = ('already_imported', 0.5, False)
    IMPORT_ADDED = ('import_added', -0.25, False)
    OTHER_DESCENDANT = ('other_descendant', -0.25, False)
    ALSO_RESTATED_BY = ('also_restated_by', 0.5, False)
    NEW_CLASS = ('new_class', -0.5, False)
    BRINGS_DECLARATIONS = ('brings_declarations', -0.25, False)
    CYCLE_CREATED = ('cycle_created', 0.0, True, NeededInput.SOURCE_CHANGE)
    EXTERNAL_DEPENDENCY_ADDED = ('external_dependency_added', 0.0, True, NeededInput.SOURCE_CHANGE)
    CROSS_PACKAGE_EDGE_ADDED = ('cross_package_edge_added', 0.0, True, NeededInput.OWNER_PICK)
    PLACED_BELOW = ('placed_below', -0.25, False)
    CONSTRUCTION_CHANGED = ('construction_changed', 0.0, True, NeededInput.SOURCE_CHANGE)
    FIELD_ORDER_CHANGED = ('field_order_changed', 0.0, True, NeededInput.SOURCE_CHANGE)
    FIELD_ORDER_READ = ('field_order_read', 0.0, True, NeededInput.SOURCE_CHANGE)
    KEYWORD_ONLY_COMPOSITION = ('keyword_only_composition', -0.25, False)
    POSITIONAL_CONSTRUCTION = ('positional_construction', 0.0, True, NeededInput.SOURCE_CHANGE)
    BASE_SERVES_OTHERS = ('base_serves_others', 0.0, True, NeededInput.OWNER_PICK)
    OWNER_NOT_CONTAINED = ('owner_not_contained', 0.0, True, NeededInput.OWNER_PICK)
    DIFFERENT_CONSTRUCTION = ('different_construction', 0.0, True, NeededInput.SOURCE_CHANGE)
    CONFLICTING_DECLARATION = ('conflicting_declaration', 0.0, True, NeededInput.SOURCE_CHANGE)
    COPIED_FROM = ('copied_from', 0.0, True, NeededInput.OPERATION)
    COPIED_HERE_ONLY = ('copied_here_only', -0.25, False)
    BUILT_WITHOUT_SOURCE = ('built_without_source', 0.0, True, NeededInput.SOURCE_CHANGE)
    COPIES_ONE_VALUE = ('copies_one_value', 1.0, False)
    SERVES_CALL_SITES = ('serves_call_sites', 0.5, False)
    NO_EXACT_SUBSTITUTION = ('no_exact_substitution', 0.0, True, NeededInput.PROOF)
    OWNED_BY_EXISTING_CLASSES = ('owned_by_existing_classes', 0.0, True, NeededInput.OWNER_PICK)
    PLAYS_SAME_ROLE = ('plays_same_role', 1.0, False)
    INHERITED_SHARE = ('inherited_share', 0.0, True, NeededInput.OPERATION)
    HOISTS_INHERITED = ('hoists_inherited', -0.25, False)
    ALSO_DECLARED_BY = ('also_declared_by', -0.5, False)
    FROZEN_DIFFERS = ('frozen_differs', 0.0, True, NeededInput.SOURCE_CHANGE)
    KEEPS_OWN_DECLARATION = ('keeps_own_declaration', 0.0, False)
SERVED_CONSUMER_CAP = 4
"At most this many shared consumers, or other restating classes, count toward a\ncandidate's score."

@dataclass(frozen=True)
class OwnerCost(SemanticRecord):
    statements_rewritten: int
    imports_added: int
    cycles_created: int

def _pascal_name(raw: str, fallback: str='Shared') -> str:
    if not (tokens := [tok for tok in re.split('[^0-9A-Za-z]+', raw) if tok]):
        return fallback
    if not (candidate := ''.join([tok[0].upper() + tok[1:] for tok in tokens])) or not candidate[0].isalpha():
        candidate = f'{fallback}{candidate}'
    if keyword.iskeyword(candidate):
        candidate = f'{candidate}Type'
    return candidate

def _snake_name(raw: str, fallback: str='value') -> str:
    if not (cleaned := re.sub('[^0-9A-Za-z]+', '_', snake_case(raw)).strip('_').lower()) or not cleaned[0].isalpha():
        cleaned = f'{fallback}_{cleaned}' if cleaned else fallback
    if keyword.iskeyword(cleaned):
        cleaned = f'{cleaned}_value'
    return cleaned

@dataclass(frozen=True)
class OwnerCandidate(ScoredByReceipts, SemanticRecord):
    module_name: str
    receipts: tuple[Receipt, ...]
    cost: OwnerCost
    confidence: float = 0.0
    tolerates_inherited_declarations: ClassVar[bool] = False

    @property
    @abstractmethod
    def subject(self) -> tuple[str, ...]:
        pass

    @property
    def kind(self) -> str:
        return snake_case(type(self).__name__.removesuffix('Owner'))

    @property
    def candidate_id(self) -> str:
        return f"{self.kind}:{'+'.join(self.subject)}"

    def pick_refusals(self, pick: OwnerPick) -> Iterator[str]:
        if not self.permitted and (not self.keyword_cure):
            yield (f'`{pick.owner}` needs: ' + '; '.join((receipt.detail for receipt in self.refusals)))
        if pick.because not in {receipt.kind.value for receipt in self.receipts}:
            yield f"the pick cites `{pick.because or '(nothing)'}`, which `{pick.owner}` carries no receipt of"

    def register_auto_pick(self, ranked: list[tuple[int, PickedOwner]]) -> None:
        if (priority := 0) > 0:
            ranked.append((priority, PickedOwner(finding='', owner=self.candidate_id, because=OwnerPick.DEFAULT_SYNTHESIZED_BECAUSE, candidate=self)))

    @abstractmethod
    def describe(self) -> str:
        pass

    def default_pick(self, finding_id: str, used_names: set[str]) -> OwnerPick | None:
        return OwnerPick(finding=finding_id, owner=self.candidate_id, because=self.receipts[0].kind.value if self.receipts else OwnerReceiptKind.HOLDS_DECLARATION.value)

    @staticmethod
    def ranked_text(candidates: Iterable[OwnerCandidate]) -> str:
        return '; '.join((f'{candidate.confidence:.2f} {candidate.describe()} (' + ', '.join((f'{receipt.weight:+.2f} {receipt.kind.value}' for receipt in candidate.receipts)) + ')' for candidate in candidates))


@dataclass(frozen=True, kw_only=True)
class SharedBaseOwner(OwnerCandidate):

    composers: tuple[str, ...]
    block: tuple[str, ...]
    keeps_both_copies: ClassVar[bool] = True
    symbol: str = ''
    def describe(self):
        return f'shared base `{self.symbol}`'

    @property
    def subject(self) -> tuple[str, ...]:
        return (self.symbol,)

    def with_kept_copy_refusal(self, refusal):
        return replace(self, receipts=(*self.receipts, refusal))

@dataclass(frozen=True, kw_only=True)
class ExistingClassOwner(OwnerCandidate):
    composers: tuple[str, ...]
    block: tuple[str, ...]
    keeps_both_copies: ClassVar[bool] = True
    symbol: str = ''
    held: tuple[str, ...] = ()

    def describe(self):
        return f'existing class `{self.symbol}`'

    @property
    def subject(self) -> tuple[str, ...]:
        return (self.symbol,)

    def with_kept_copy_refusal(self, refusal):
        return replace(self, receipts=(*self.receipts, refusal))

@dataclass(frozen=True, kw_only=True)
class ComposeExistingOwner(OwnerCandidate):
    composers: tuple[str, ...]
    block: tuple[str, ...]
    keeps_both_copies: ClassVar[bool] = True
    symbols: tuple[str, ...] = ()
    subject = AliasProperty[tuple[str, ...]]('symbols')

    def describe(self):
        return 'existing classes ' + ' + '.join((f'`{symbol}`' for symbol in self.symbols))

    def with_kept_copy_refusal(self, refusal):
        return replace(self, receipts=(*self.receipts, refusal))


@dataclass(frozen=True, kw_only=True)
class DeleteAndRedirectOwner(OwnerCandidate):

    composers: tuple[str, ...]
    block: tuple[str, ...]
    symbol: str = ''
    keeps_both_copies: ClassVar[bool] = False
    subject = AliasProperty[tuple[str, ...]]('composers')
    def describe(self):
        return f"delete {', '.join((f'`{name}`' for name in self.composers))} and use `{self.symbol}`"

    def with_kept_copy_refusal(self, refusal):
        return self

@dataclass(frozen=True, kw_only=True)
class HoldSourceOwner(OwnerCandidate):

    composers: tuple[str, ...]
    block: tuple[str, ...]
    symbol: str = ''
    keeps_both_copies: ClassVar[bool] = False
    subject = AliasProperty[tuple[str, ...]]('composers')
    def describe(self) -> str:
        return f"{', '.join((f'`{name}`' for name in self.composers))} holds a `{self.symbol}` instead of the copy"

    def default_pick(self, finding_id: str, used_names: set[str]) -> OwnerPick | None:
        return None if (base := super().default_pick(finding_id, used_names)) is None else None if (field_name := reserve_fresh_declaration_name(_snake_name(self.symbol.rpartition('.')[2], 'carrier'), used_names)) is None else replace(base, name=field_name)

    def with_kept_copy_refusal(self, refusal):
        return self
_PLACEHOLDER_MIXIN_DOCSTRING_RE = re.compile('^(?:Shared|Hoisted)\\s+.+\\s+declarations(?:\\s+from\\s+\\S+)?\\.?$', re.IGNORECASE)

def _concatenated_block_mixin_name(block: tuple[str, ...]) -> str | None:
    return None if len(block) < 2 else f"{_pascal_name('_'.join(block[:2]), 'Shared')}Mixin"

@dataclass(frozen=True, kw_only=True)
class NewMixinOwner(OwnerCandidate):
    composers: tuple[str, ...]
    block: tuple[str, ...]
    keeps_both_copies: ClassVar[bool] = True
    anchor: str
    uses_existing_module: ClassVar[bool] = True

    @property
    def subject(self) -> tuple[str, ...]:
        return (self.module_name,)

    def pick_refusals(self, pick: OwnerPick) -> Iterator[str]:
        yield from super().pick_refusals(pick)
        name = pick.name or ''
        judgement = (pick.judgement or '').strip()
        if not name.isidentifier():
            yield 'a new mixin needs a class `name`'
        else:
            if has_numbered_declaration_suffix(name):
                yield f'mixin name `{name}` uses a numbered suffix; choose a domain concept name or reuse an existing owner'
            if (concat_name := _concatenated_block_mixin_name(self.block)) is not None and name == concat_name:
                yield f'mixin name `{name}` concatenates attribute names; name the shared domain concept in `name` (or decline with `owner: null` if the field names only coincide)'
        if not judgement:
            yield 'a new mixin needs a `judgement`: what the class is, for its docstring'
        elif _PLACEHOLDER_MIXIN_DOCSTRING_RE.match(judgement):
            yield 'mixin `judgement` restates field names (`Shared ... declarations.`); state the shared domain concept it owns'

    def describe(self) -> str:
        return f'new mixin in `{self.module_name}`'

    def default_pick(self, finding_id: str, used_names: set[str]) -> OwnerPick | None:
        return None

    @classmethod
    def declaration_location_phrase(cls, module_name):
        return f'a new class in `{module_name}`'

    def with_kept_copy_refusal(self, refusal):
        return replace(self, receipts=(*self.receipts, refusal))

@dataclass(frozen=True, kw_only=True)
class NewModuleMixinOwner(NewMixinOwner):
    uses_existing_module: ClassVar[bool] = False

    def describe(self):
        return f'new mixin in a new module of `{self.module_name}`'

    @classmethod
    def declaration_location_phrase(cls, module_name):
        return f'a new class in a new module of `{module_name}`'

@dataclass(frozen=True, kw_only=True)
class HoistingMixinOwner(NewMixinOwner):
    base: str
    restater: str
    hoisted: tuple[str, ...]
    hoist_composers: tuple[str, ...]
    hoist_module_name: str | None = None
    tolerates_inherited_declarations: ClassVar[bool] = True

    def hoist_subject(self, base_module: str) -> str:
        return self.hoist_module_name or base_module

    def pick_refusals(self, pick: OwnerPick) -> Iterator[str]:
        yield from super().pick_refusals(pick)
        hoisted_name = pick.hoisted_name or ''
        hoisted_judgement = (pick.hoisted_judgement or '').strip()
        if not hoisted_name.isidentifier():
            yield f'hoisting {list(self.hoisted)} out of `{self.base}` needs a class `hoisted_name`'
        elif has_numbered_declaration_suffix(hoisted_name):
            yield f'hoisted mixin name `{hoisted_name}` uses a numbered suffix; choose a domain concept name'
        if not hoisted_judgement:
            yield f'hoisting {list(self.hoisted)} out of `{self.base}` needs a `hoisted_judgement`: what that class is, for its docstring'
        elif _PLACEHOLDER_MIXIN_DOCSTRING_RE.match(hoisted_judgement):
            yield 'hoisted `hoisted_judgement` restates field names; state the domain concept it owns'

    def describe(self) -> str:
        return f'new mixin in `{self.module_name}`, after hoisting {list(self.hoisted)} out of `{self.base}`'

@dataclass(frozen=True)
class OwnerPickOutcome(SemanticRecord):
    finding: str
    outcome: str
    detail: str

@dataclass(frozen=True)
class OwnerPick(SemanticRecord):
    hoisted_name: str | None = field(default=None, kw_only=True)
    hoisted_judgement: str | None = field(default=None, kw_only=True)
    consumer_methods: tuple[ConsumerMethodPick, ...] = field(default=(), kw_only=True)
    product_axes: tuple[ProductAxisPick, ...] = field(default=(), kw_only=True)
    DEFAULT_SYNTHESIZED_BECAUSE: ClassVar[str] = 'default_synthesized'
    finding: str
    owner: str | None
    because: str
    name: str | None = None
    judgement: str | None = None

    def resolved(self, candidates: Sequence[OwnerCandidate]) -> OwnerPickResolution:
        if self.owner is None:
            return DeclinedPick(self.because)
        if (candidate := next((owner for owner in candidates if owner.candidate_id == self.owner), None)) is None:
            return RejectedPick(f'`{self.owner}` is not a candidate of this finding')
        for refusal in candidate.pick_refusals(self):
            return RejectedPick(refusal)
        return PickedOwner(finding=self.finding, owner=self.owner, because=self.because, name=self.name, judgement=self.judgement, hoisted_name=self.hoisted_name, hoisted_judgement=self.hoisted_judgement, candidate=candidate)

    def base_outcome(self, finding):
        if self.owner is None:
            return (OwnerPickOutcome(finding.stable_id, 'declined', self.because), None)
        expected_owner = finding.metrics.base_pick_owner_name(finding.authority_evidence) if isinstance(finding.metrics, DeclaredBasePickMetrics) else None
        owner_label = finding.metrics.base_pick_owner_label if isinstance(finding.metrics, DeclaredBasePickMetrics) else 'declaring family'
        if expected_owner is None or self.owner != expected_owner:
            return (OwnerPickOutcome(finding.stable_id, 'rejected', f'`{self.owner}` is not the {owner_label} `{expected_owner}` for this finding'), None)
        if self.consumer_methods:
            if any((not method.name or not method.judgement for method in self.consumer_methods)):
                return (OwnerPickOutcome(finding.stable_id, 'rejected', 'each consumer method pick needs a method name and one-line judgement'), None)
            pick_cls = DefaultSynthesizedBasePick if self.because == self.DEFAULT_SYNTHESIZED_BECAUSE else DefaultSynthesizedBasePick
            return (OwnerPickOutcome(finding.stable_id, 'picked', f"methods `{', '.join((method.name for method in self.consumer_methods))}`"), pick_cls(self.name or self.consumer_methods[0].name, self.judgement or self.consumer_methods[0].judgement, hoisted_name=self.hoisted_name, hoisted_judgement=self.hoisted_judgement, consumer_methods=self.consumer_methods))
        if self.product_axes:
            if any((not axis.members or not axis.name or (not axis.judgement) for axis in self.product_axes)):
                return (OwnerPickOutcome(finding.stable_id, 'rejected', 'each product axis pick needs members, a mixin name, and one-line judgement'), None)
            pick_cls = DefaultSynthesizedBasePick if self.because == self.DEFAULT_SYNTHESIZED_BECAUSE else DefaultSynthesizedBasePick
            return (OwnerPickOutcome(finding.stable_id, 'picked', f"axes `{', '.join((axis.name for axis in self.product_axes))}`"), pick_cls(self.name or self.product_axes[0].name, self.judgement or self.product_axes[0].judgement, product_axes=self.product_axes))
        if not self.name or not self.judgement:
            return (OwnerPickOutcome(finding.stable_id, 'rejected', 'a new base needs its class name and one-line judgement'), None)
        pick_cls = DefaultSynthesizedBasePick if self.because == self.DEFAULT_SYNTHESIZED_BECAUSE else DefaultSynthesizedBasePick
        return (OwnerPickOutcome(finding.stable_id, 'picked', f'base `{self.name}`'), pick_cls(self.name, self.judgement, hoisted_name=self.hoisted_name, hoisted_judgement=self.hoisted_judgement))

@dataclass(frozen=True, kw_only=True)
class OwnerPickResolution(ABC):

    def outcome(self, finding):
        return self._fn_outcome(self, finding)
    _state: tuple[object, ...] = ()
    _fn_outcome: object = None

    def picked(self):
        return ()

def DeclinedPick(because: str) -> OwnerPickResolution:
    return OwnerPickResolution(_state=(because,), _fn_outcome=lambda self, finding: OwnerPickOutcome(finding, 'declined', self._state[0]))

def RejectedPick(reason: str) -> OwnerPickResolution:
    return OwnerPickResolution(_state=(reason,), _fn_outcome=lambda self, finding: OwnerPickOutcome(finding, 'rejected', self._state[0]))

@dataclass(frozen=True, kw_only=True)
class PickedOwner(OwnerPick, OwnerPickResolution):
    candidate: OwnerCandidate = field()

    def outcome(self, finding):
        return OwnerPickOutcome(finding, 'picked', f'{self.owner} because {self.because}')

    def picked(self):
        return (self,)

@dataclass(frozen=True)
class ModuleImportGraph:
    imports: Mapping[str, frozenset[str]]
    direct_external_roots: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
    _reachable: dict[str, frozenset[str]] = field(default_factory=dict, compare=False, repr=False)
    _transitive_external_roots: dict[str, frozenset[str]] = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def from_aliases(cls, aliases_by_module: Mapping[str, Iterable[str]]) -> ModuleImportGraph:
        modules = frozenset(aliases_by_module)
        repo_roots = frozenset((module.split('.', 1)[0] for module in modules))
        stdlib_roots = sys.stdlib_module_names

        def scanned_modules(target: str) -> Iterator[str]:
            parts = target.split('.')
            for length in range(1, len(parts) + 1):
                if (candidate := '.'.join(parts[:length])) in modules:
                    yield candidate
        imports_by_module: dict[str, frozenset[str]] = {}
        external_by_module: dict[str, frozenset[str]] = {}
        for module, targets in aliases_by_module.items():
            target_tuple = tuple(targets)
            imports_by_module[module] = frozenset((imported for target in target_tuple for imported in scanned_modules(target) if imported != module))
            external_by_module[module] = frozenset((root for target in target_tuple if target and (root := target.split('.', 1)[0]) not in stdlib_roots and (root not in repo_roots)))
        return cls(imports_by_module, direct_external_roots=external_by_module)

    def transitive_external_roots(self, module: str) -> frozenset[str]:
        if (cached := self._transitive_external_roots.get(module)) is None:
            cached = self._transitive_external_roots[module] = frozenset({_item for dep in self.reachable(module) for _item in self.direct_external_roots.get(dep, ())})
        return cached

    def introduced_external_roots(self, importer: str, imported: str) -> tuple[str, ...]:
        return () if importer == imported or self.reaches(importer, imported) else tuple(sorted(self.transitive_external_roots(imported) - self.transitive_external_roots(importer)))

    def imports_directly(self, importer: str, imported: str) -> bool:
        return importer == imported or imported in self.imports.get(importer, ())

    def reaches(self, start: str, goal: str) -> bool:
        return goal in self.reachable(start)

    def reachable(self, start: str) -> frozenset[str]:
        if (reachable := self._reachable.get(start)) is None:
            seen = {start}
            pending = [start]
            while pending:
                for imported in self.imports.get(pending.pop(), ()):
                    if imported not in seen:
                        seen.add(imported)
                        pending.append(imported)
            reachable = self._reachable[start] = frozenset(seen)
        return reachable

    def module_of(self, qualified_name: str) -> str | None:
        parts = qualified_name.split('.')
        return next(('.'.join(parts[:length]) for length in range(len(parts) - 1, 0, -1) if '.'.join(parts[:length]) in self.imports), None)

    def can_bind_at(self, home: str, read: str, users: Iterable[str]) -> bool:
        return read == home or not (self.reaches(read, home) or any((read == user or self.reaches(read, user) for user in users if user != home)))

    @cached_property
    def package_modules(self) -> frozenset[str]:
        packages: set[str] = set()
        for module in self.imports:
            prefix, sep, _leaf = module.rpartition('.')
            while sep:
                if prefix in packages:
                    break
                packages.add(prefix)
                prefix, sep, _leaf = prefix.rpartition('.')
        return frozenset(packages)

    def package_layer(self, module: str) -> str | None:
        return None if len((parts := module.split('.'))) < 2 else subpkg if (subpkg := f'{parts[0]}.{parts[1]}') in self.package_modules else parts[0] if parts[0] in self.package_modules else None

    @cached_property
    def existing_package_edges(self) -> frozenset[tuple[str, str]]:
        return frozenset(((src, dst) for module, deps in self.imports.items() if (src := self.package_layer(module)) is not None for dep in deps if (dst := self.package_layer(dep)) is not None and dst != src))

    def introduced_package_edge(self, importer: str, imported: str) -> tuple[str, str] | None:
        if importer == imported or self.reaches(importer, imported):
            return None
        src = self.package_layer(importer)
        dst = self.package_layer(imported)
        return None if src is None or dst is None or src == dst or ((src, dst) in self.existing_package_edges) else (src, dst)

    def shared_lower_module(self, users: Iterable[str], reads: Iterable[str]=(), *, homes_among_users: Iterable[str]=(), above: Iterable[str]=(), modes: Mapping[str, object]=MappingProxyType({}), source: str='', layer: frozenset[str]=frozenset()) -> LowerHome | None:
        importers = frozenset(users)
        allowed = frozenset(homes_among_users) & importers
        read_modules = frozenset(reads)
        readers = frozenset(above)
        if any((read in readers or self.reaches(read, reader) for read in read_modules for reader in readers)):
            return None
        package = common_package(importers)
        within = f'{package}.' if package else ''
        packages = self.package_modules
        if source:
            candidates = sorted((module for module in allowed if module in self.imports))
        elif importers:
            iterator = iter(importers)
            common = set(self.reachable(next(iterator)))
            for importer in iterator:
                common &= self.reachable(importer)
                if not common:
                    return None
            candidates = sorted((module for module in common if module in self.imports))
        else:
            candidates = sorted(self.imports)
        read_reach = {read: self.reachable(read) for read in read_modules}
        qualifying_list: list[str] = []
        for module in candidates:
            if module in importers and module not in allowed or not (module.startswith(within) if package else '.' in module) or module in packages or (module in readers) or (source and (not all((module in self.reachable(importer) for importer in importers if importer != module)))) or (not (mod_reach := self.reachable(module)).isdisjoint(importers - {module})) or (readers and (not mod_reach.isdisjoint(readers))):
                continue
            if read_modules:
                other_importers = importers - {module}
                if not all((read == module or (module not in read_reach[read] and read_reach[read].isdisjoint(other_importers)) for read in read_modules)):
                    continue
            qualifying_list.append(module)
        if not (qualifying := tuple(qualifying_list)):
            return None
        qualifying_set = frozenset(qualifying)
        imported_by_other_qualifying: set[str] = set()
        if len(qualifying) > 1:
            for other in qualifying:
                if len((reached := (self.reachable(other) & qualifying_set))) > 1:
                    imported_by_other_qualifying.update(reached - {other})
        source_mode = modes.get(source)
        has_layer = bool(layer)
        return LowerHome((ranked := sorted(qualifying, key=lambda module: (has_layer and module not in layer, modes.get(module) != source_mode, module in importers, module in imported_by_other_qualifying, module)))[0], modes.get(ranked[0]) == source_mode)

    def pinning_reads(self, users: Iterable[str], reads: Iterable[str]) -> tuple[str, ...]:
        importers = frozenset(users)
        return tuple(sorted((read for read in frozenset(reads) if read in importers or any((self.reaches(read, user) for user in importers)))))

@dataclass(frozen=True)
class LowerHome:
    module: str
    keeps_annotation_mode: bool

def common_package(modules: Iterable[str]) -> str:
    if not (packages := [module.split('.')[:-1] for module in modules]):
        return ''
    shared = packages[0]
    for parts in packages[1:]:
        length = 0
        while length < min(len(shared), len(parts)) and shared[length] == parts[length]:
            length += 1
        shared = shared[:length]
    return '.'.join(shared)

@dataclass(frozen=True, kw_only=True)
class BaseRegimeCompatibility(ABC):

    def with_owner_receipt(self, receipts: tuple[Receipt, ...]) -> tuple[Receipt, ...]:
        return self._fn_with_owner_receipt(self, receipts)
    _state: tuple[object, ...] = ()
    _fn_with_owner_receipt: object = None
CompatibleBaseRegime = partial(BaseRegimeCompatibility, _fn_with_owner_receipt=lambda self, receipts: receipts)

def _incompatiblebaseregime_with_owner_receipt(self, receipts):
    return (*receipts, Receipt(OwnerReceiptKind.DIFFERENT_CONSTRUCTION, f'Python forbids sharing a base class across base-class regimes ({self._state[0]})', self._state[1]))

def IncompatibleBaseRegime(detail: str, locations: tuple[SourceLocation, ...]) -> BaseRegimeCompatibility:
    return BaseRegimeCompatibility(_state=(detail, locations), _fn_with_owner_receipt=_incompatiblebaseregime_with_owner_receipt)
COMPATIBLE_BASE_REGIME = CompatibleBaseRegime()

@dataclass(frozen=True)
class BlockOwnerQuestion:
    first: CompactIndexedClass
    second: CompactIndexedClass
    block: tuple[str, ...]
    weights: Mapping[str, float]
    copies_of: Callable[[str], tuple[tuple[SourceLocation, tuple[str, ...]], ...]]
    holders_of: Callable[[str], frozenset[str]]
    own_holders_of: Callable[[str], frozenset[str]]
    declared_names: Callable[[str], frozenset[str]]
    required_fields: frozenset[str]
    block_fields: frozenset[str]
    copyable_block_fields: frozenset[str]
    constructions_of: Callable[[str], tuple[SourceLocation, ...]]
    positional_constructions_of: Callable[[str], tuple[SourceLocation, ...]]
    same_construction: Callable[[CompactIndexedClass, CompactIndexedClass], bool]
    declares_differently: Callable[[str, str], bool]
    class_for: Callable[[str], CompactIndexedClass | None]
    ancestors_of: Callable[[str], tuple[str, ...]]
    descendants_of: Callable[[str], tuple[str, ...]]
    consumers_of: Callable[[CompactIndexedClass], frozenset[tuple[str, str]]]
    use_locations: Callable[[CompactIndexedClass], Mapping[tuple[str, str], SourceLocation]]
    imports: ModuleImportGraph
    field_order_read: Callable[[Iterable[str]], str | None]
    base_regime: BaseRegimeCompatibility = COMPATIBLE_BASE_REGIME
    EXISTING_CLASS_LIMIT: ClassVar[int] = 3
    SHARED_BASE_LIMIT: ClassVar[int] = 3
    COVERING_SET_LIMIT: ClassVar[int] = 3

    def candidates(self) -> tuple[OwnerCandidate, ...]:
        covering = self._covering_owners()
        composed = (self._covering_candidate(covering),) if covering else ()
        found: tuple[SharedBaseOwner | ExistingClassOwner | ComposeExistingOwner | DeleteAndRedirectOwner | HoldSourceOwner | NewMixinOwner, ...] = (*self._shared_bases(), *self._existing_classes(), *composed, *self._new_mixins(covering, any((owner.permitted for owner in composed))))
        if (copy := self._copy()) is None:
            return ranked(found)
        copier, source, locations = copy
        copy_owner = self._copy_owner(copier, source, locations)
        refusal = Receipt(OwnerReceiptKind.COPIED_FROM, f'`{copier.qualname}` is built from the block copied field by field off one value: an owner both compose keeps both copies', locations[:4], count=len(locations)) if copy_owner.permitted else Receipt(OwnerReceiptKind.COPIED_HERE_ONLY, f'`{copier.qualname}` is built from the block copied off one value here, and from other values elsewhere: both keep their copy of the block', locations[:4], count=len(locations))
        return ranked((*(candidate.with_kept_copy_refusal(refusal) for candidate in found), copy_owner))

    def _copy(self) -> tuple[CompactIndexedClass, CompactIndexedClass, tuple[SourceLocation, ...]] | None:
        if not self.copyable_block_fields:
            return None
        for copier, source in (self.pair, self.pair[::-1]):
            if (locations := tuple((location for location, fields in self.copies_of(copier.symbol) if self.copyable_block_fields <= frozenset(fields)))):
                return (copier, source, locations)
        return None

    def _copy_owner(self, copier: CompactIndexedClass, source: CompactIndexedClass, locations: tuple[SourceLocation, ...]) -> SharedBaseOwner | ExistingClassOwner | ComposeExistingOwner | DeleteAndRedirectOwner | HoldSourceOwner | NewMixinOwner:
        receipt = Receipt(OwnerReceiptKind.COPIES_ONE_VALUE, f'`{copier.qualname}` copies the block off one value field by field', locations[:4], count=len(locations))
        cost = OwnerCost(statements_rewritten=len(self.block) + len(locations), imports_added=0, cycles_created=0)
        if self.declared_names(copier.symbol) <= self.declared_names(source.symbol):
            return DeleteAndRedirectOwner(module_name=source.module_name, receipts=(receipt,), cost=cost, composers=(copier.symbol,), block=self.block, symbol=source.symbol)
        copied = frozenset(((location.file_path, location.line) for location in locations))
        elsewhere = tuple((location for location in self.constructions_of(copier.symbol) if (location.file_path, location.line) not in copied))
        introduced_ext = self.imports.introduced_external_roots(copier.module_name, source.module_name)
        return HoldSourceOwner(module_name=copier.module_name, receipts=(receipt, *((Receipt(OwnerReceiptKind.BUILT_WITHOUT_SOURCE, f'`{copier.qualname}` is also built from other values: there is no `{source.qualname}` to hold there', elsewhere[:4], count=len(elsewhere)),) if elsewhere else ()), *((Receipt(OwnerReceiptKind.EXTERNAL_DEPENDENCY_ADDED, f'holding `{source.qualname}` from `{source.module_name}` in `{copier.module_name}` would introduce third-party dependency ' + ', '.join((f'`{root}`' for root in introduced_ext)), (_location(source),), count=len(introduced_ext)),) if introduced_ext else ())), cost=cost, composers=(copier.symbol,), block=self.block, symbol=source.symbol)

    @property
    def pair(self) -> tuple[CompactIndexedClass, CompactIndexedClass]:
        return (self.first, self.second)

    def _family(self) -> frozenset[str]:
        return frozenset((symbol for indexed_class in self.pair for symbol in (indexed_class.symbol, *self.ancestors_of(indexed_class.symbol), *self.descendants_of(indexed_class.symbol))))

    def _shared_bases(self) -> Iterator[SharedBaseOwner]:
        for symbol in [symbol for symbol in self.ancestors_of(self.first.symbol) if symbol in set(self.ancestors_of(self.second.symbol))][:self.SHARED_BASE_LIMIT]:
            if (base := self.class_for(symbol)) is None:
                continue
            below = set(self.descendants_of(symbol)) - {self.first.symbol, self.second.symbol} - set(self.descendants_of(self.first.symbol)) - set(self.descendants_of(self.second.symbol))
            restaters = sorted(below & set(self._co_restaters()))
            others = sorted(below - set(restaters))
            held = self._held(symbol)
            receipts = [Receipt(OwnerReceiptKind.ANCESTOR_OF_BOTH, f'`{base.qualname}` is an ancestor of both', (_location(base),)), *self._holding_receipts(base, held), *self._consumer_receipts(base), *self._conflict_receipts(base), *self._restater_receipts(restaters), *self._construction_receipts(base, tuple((name for name in self.block if name not in held)), (symbol, *others))]
            composer_constructed = {composer: locations for composer in self._composers() if (locations := self.positional_constructions_of(composer))}
            if (composer_positional := tuple((location for locations in composer_constructed.values() for location in locations))):
                receipts.append(KeywordCuredReceipt(OwnerReceiptKind.POSITIONAL_CONSTRUCTION, f'{len(composer_positional)} construction(s) of a composer bind fields by position; folding into the shared base would shift them', composer_positional[:4], count=len(composer_positional), constructed=tuple(composer_constructed)))
            if (inherited_in_block := tuple((name for name in self.block if not {self.first.symbol, self.second.symbol} <= self.own_holders_of(name)))):
                receipts.append(Receipt(OwnerReceiptKind.INHERITED_SHARE, f'`{base.qualname}` cannot fold inherited declaration(s) ' + ', '.join((f'`{name}`' for name in inherited_in_block)) + '; a fold moves only declarations both children make themselves', (_location(base),)))
            if others:
                receipts.append(Receipt(OwnerReceiptKind.BASE_SERVES_OTHERS, f'`{base.qualname}` has descendants that do not restate the block; a fold is proved only for a base whose every descendant restates it', (_location(base),)))
                receipts.append(Receipt(OwnerReceiptKind.OTHER_DESCENDANT, f'{len(others)} other descendant(s) would gain the block: ' + ', '.join((f'`{other}`' for other in others[:4])), tuple((_location(indexed_class) for other in others[:4] if (indexed_class := self.class_for(other)) is not None)), count=len(others)))
            yield SharedBaseOwner(module_name=base.module_name, receipts=tuple(receipts), cost=OwnerCost(statements_rewritten=len(self.block) - len(held) + (2 + len(restaters)) * len(self.block), imports_added=0, cycles_created=0), composers=self._composers(), block=self.block, symbol=symbol)

    def _composers(self) -> tuple[str, ...]:
        return (self.first.symbol, self.second.symbol, *self._co_restaters())

    def _composer_classes(self) -> tuple[CompactIndexedClass, ...]:
        return (*self.pair, *(indexed_class for symbol in self._co_restaters() if (indexed_class := self.class_for(symbol)) is not None))

    def _composer_modules(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((indexed_class.module_name for indexed_class in self._composer_classes())))

    def _held(self, symbol: str) -> tuple[str, ...]:
        return tuple((name for name in self.block if symbol in self.holders_of(name)))

    def _existing_classes(self) -> Iterator[ExistingClassOwner]:
        family = self._family()
        counts: dict[str, int] = {}
        for name in self.block:
            for symbol in self.holders_of(name) - family:
                if self.descendants_of(symbol) and (indexed := self.class_for(symbol)) is not None and (not indexed.declared_identity_reasons):
                    counts[symbol] = counts.get(symbol, 0) + 1
        for symbol in sorted(counts, key=lambda symbol: (-counts[symbol], symbol))[:self.EXISTING_CLASS_LIMIT]:
            if (owner := self.class_for(symbol)) is None:
                continue
            held = self._held(symbol)
            receipts = [*self._holding_receipts(owner, held), *self._widened_receipts(owner, held), *self._brought_receipts(owner), *self._consumer_receipts(owner), *self._conflict_receipts(owner), *self._construction_receipts(owner, tuple((name for name in self.block if name not in held)), (symbol, *(descendant for descendant in self.descendants_of(symbol) if descendant not in (self.first.symbol, self.second.symbol))))]
            receipts.extend(self._field_order_receipts(owner, (*(owner.own_dataclass_field_names or ()), *(name for name in self.first.own_dataclass_field_names or () if name in self.block and name not in held)), keyword_only_route=False, composers=self._composers()))
            if not self.same_construction(owner, self.first):
                receipts.append(Receipt(OwnerReceiptKind.DIFFERENT_CONSTRUCTION, f'`{owner.qualname}` is created differently from `{self.first.qualname}` (dataclass declaration, metaclass or class keywords): composing it changes construction', (_location(owner), _location(self.first))))
            imports, cycles, import_receipts = self._import_receipts(owner.module_name, (owner,))
            yield ExistingClassOwner(module_name=owner.module_name, receipts=(*receipts, *import_receipts), cost=OwnerCost(statements_rewritten=len(self.block) - len(held) + 2 + 2 * len(self.block), imports_added=imports, cycles_created=cycles), composers=self._composers(), block=self.block, symbol=symbol, held=held)

    def _covering_owners(self) -> tuple[CompactIndexedClass, ...]:
        family = self._family()
        owned: dict[str, frozenset[str]] = {}
        for name in self.block:
            for symbol in self.own_holders_of(name) - family:
                if self.descendants_of(symbol) and (indexed := self.class_for(symbol)) is not None and (not indexed.declared_identity_reasons):
                    owned[symbol] = owned.get(symbol, frozenset()) | {name}
        block = frozenset(self.block)
        members = sorted((symbol for symbol, names in owned.items() if names != block))
        for size in range(2, min(self.COVERING_SET_LIMIT, len(members)) + 1):
            if (covers := [combination for combination in combinations(members, size) if frozenset().union(*(owned[symbol] for symbol in combination)) == block and all((other not in self.ancestors_of(symbol) for symbol in combination for other in combination))]):
                return tuple((indexed_class for symbol in self._base_order(min(covers, key=lambda combination: (len(self._brought_names(combination)), -sum((len(self.descendants_of(symbol)) for symbol in combination)), combination))) if (indexed_class := self.class_for(symbol)) is not None))
        return ()

    def _brought_names(self, symbols: Iterable[str]) -> frozenset[str]:
        return frozenset().union(*(self.declared_names(symbol) for symbol in symbols)) - set(self.block) - self.declared_names(self.first.symbol) - self.declared_names(self.second.symbol)

    def _base_order(self, symbols: Sequence[str]) -> tuple[str, ...]:
        fields = tuple(self.first.own_dataclass_field_names or ())

        def leading(symbol: str) -> int:
            return min([fields.index(name) for name in self.block if name in fields and symbol in self.own_holders_of(name)], default=len(fields))
        return tuple(sorted(symbols, key=lambda symbol: (-leading(symbol), symbol)))

    def _covering_candidate(self, owners: tuple[CompactIndexedClass, ...]) -> ComposeExistingOwner:
        receipts: list[Receipt] = []
        imports_added = cycles_created = 0
        for owner in owners:
            held = tuple((name for name in self.block if owner.symbol in self.own_holders_of(name)))
            imports, cycles, import_receipts = self._import_receipts(owner.module_name, (owner,))
            imports_added += imports
            cycles_created += cycles
            receipts.extend((*self._holding_receipts(owner, held), *self._brought_receipts(owner), *self._consumer_receipts(owner), *self._conflict_receipts(owner), *import_receipts))
            if not self.same_construction(owner, self.first):
                receipts.append(Receipt(OwnerReceiptKind.DIFFERENT_CONSTRUCTION, f'`{owner.qualname}` is created differently from `{self.first.qualname}` (dataclass declaration, metaclass or class keywords): composing it changes construction', (_location(owner), _location(self.first))))
        receipts.extend(self._field_order_receipts(owners[-1], tuple((name for owner in reversed(owners) for name in owner.own_dataclass_field_names or ())), keyword_only_route=False, composers=self._composers()))
        return ComposeExistingOwner(module_name=owners[0].module_name, receipts=tuple(receipts), cost=OwnerCost(statements_rewritten=(2 + len(self._co_restaters())) * (len(owners) + len(self.block)), imports_added=imports_added, cycles_created=cycles_created), composers=self._composers(), block=self.block, symbols=tuple((owner.symbol for owner in owners)))

    def _new_mixins(self, covering: tuple[CompactIndexedClass, ...], covering_composes: bool) -> Iterator[NewMixinOwner]:
        declared = tuple((name for name in self.block if {self.first.symbol, self.second.symbol} <= self.own_holders_of(name)))
        inherited_share = (Receipt(OwnerReceiptKind.INHERITED_SHARE, 'a new mixin takes only what both classes declare themselves (' + (', '.join((f'`{name}`' for name in declared)) or 'nothing') + '), too little to compose: the rest is inherited, so the move needs an operation that composes the inherited owner', ()),) if len(declared) < len(self.block) and sum((self.weights[name] for name in declared)) < MINIMUM_SHARED_WEIGHT else ()
        owned_elsewhere = (Receipt(OwnerReceiptKind.OWNED_BY_EXISTING_CLASSES, 'the block is already declared by ' + ' + '.join((f'`{owner.qualname}`' for owner in covering)) + ', which other classes compose: a new mixin would be another copy', tuple((_location(owner) for owner in covering))) if covering_composes else Receipt(OwnerReceiptKind.ALSO_DECLARED_BY, 'the block is also declared by ' + ' + '.join((f'`{owner.qualname}`' for owner in covering)) + ', which both classes cannot compose: identical declarations there are evidence of one concept, not its owner', tuple((_location(owner) for owner in covering))),) if covering else ()
        effective = self._declared_part(declared) if len(declared) < len(self.block) and (not inherited_share) else self
        placed: set[str] = set()
        for anchor_module in dict.fromkeys((indexed_class.module_name for indexed_class in effective.pair)):
            module_name, kind, imports, cycles, import_receipts = effective._placement(anchor_module)
            if module_name in placed:
                continue
            placed.add(module_name)
            restaters = effective._co_restaters()
            composers = effective._composers()
            anchor = min((indexed_class for indexed_class in effective._composer_classes() if indexed_class.module_name == anchor_module), key=lambda indexed_class: indexed_class.line)
            order_receipts = effective._field_order_receipts(anchor, tuple((name for name in anchor.own_dataclass_field_names or () if name in effective.block)), keyword_only_route=True, composers=composers)
            receipts = effective.base_regime.with_owner_receipt((Receipt(OwnerReceiptKind.NEW_CLASS, kind.declaration_location_phrase(module_name) + f' declares the {len(effective.block)}-declaration block, copied from `{anchor.qualname}`', ()), *effective._restater_receipts(restaters), *effective._frozenness_receipts((effective.first.symbol, effective.second.symbol), effective._whole_block_restaters(), effective.block), *import_receipts, *order_receipts, *owned_elsewhere))
            cost = OwnerCost(statements_rewritten=1 + len(effective.block) + (2 + len(restaters)) * (1 + len(effective.block)), imports_added=imports, cycles_created=cycles)
            hoists = self._hoists(declared) if inherited_share else ()
            composer_modules = effective._composer_modules()
            for base, restater, hoisted in hoists:
                required = (base.symbol, restater.symbol)
                kept, _ = self._frozenness_split(required, self._hoist_restaters(required, hoisted), hoisted)
                hoist_composers = (*required, *kept)
                hoist_composer_modules = tuple(dict.fromkeys((indexed_class.module_name for symbol in hoist_composers if (indexed_class := self.class_for(symbol)) is not None)))
                hoist_module_name, hoist_cycle_receipts = self._hoist_placement(base, hoist_composer_modules, hoisted, outer_module=module_name, outer_is_existing_module=kind.uses_existing_module, composer_modules=composer_modules)
                yield HoistingMixinOwner(module_name=module_name, anchor=anchor.symbol, receipts=tuple(dict.fromkeys((*receipts, *hoist_cycle_receipts, *self._declared_part(declared).refusals_of_new_mixin(module_name), Receipt(OwnerReceiptKind.HOISTS_INHERITED, f'`{base.qualname}` declares the inherited ' + ', '.join((f'`{name}`' for name in hoisted)) + f': they move into a new class `{base.qualname}` and `{restater.qualname}` compose', (_location(base),)), *self._frozenness_receipts((base.symbol, restater.symbol), self._hoist_restaters((base.symbol, restater.symbol), hoisted), hoisted), *self._field_order_receipts(base, hoisted, keyword_only_route=True, composers=hoist_composers)))), cost=replace(cost, statements_rewritten=cost.statements_rewritten + 3 * (1 + len(hoisted))), composers=self._composers(), block=self.block, base=base.symbol, restater=restater.symbol, hoisted=hoisted, hoist_composers=hoist_composers, hoist_module_name=hoist_module_name)
            if not hoists:
                yield kind(module_name=module_name, anchor=anchor.symbol, receipts=(*receipts, *inherited_share), cost=cost, composers=composers, block=effective.block)

    def _declared_part(self, declared: Sequence[str]) -> BlockOwnerQuestion:
        kept = frozenset(declared)
        return replace(self, block=tuple(declared), block_fields=self.block_fields & kept, copyable_block_fields=self.copyable_block_fields & kept, required_fields=self.required_fields & kept)

    def refusals_of_new_mixin(self, module_name: str) -> tuple[Receipt, ...]:
        candidates = self.candidates()
        return tuple((receipt for candidate in matching for receipt in candidate.refusals)) if (matching := tuple((candidate for candidate in candidates if type(candidate) is NewMixinOwner and candidate.module_name == module_name))) else tuple(dict.fromkeys((receipt for candidate in new_mixins for receipt in candidate.refusals))) if (new_mixins := tuple((candidate for candidate in candidates if isinstance(candidate, NewMixinOwner)))) else ()

    def _hoists(self, declared: Sequence[str]) -> tuple[tuple[CompactIndexedClass, CompactIndexedClass, tuple[str, ...]], ...]:
        inherited = tuple((name for name in self.block if name not in declared))
        if not declared or not inherited:
            return ()
        for heir, restater in (self.pair, self.pair[::-1]):
            if all((restater.symbol in self.own_holders_of(name) for name in self.block)):
                for symbol in self.ancestors_of(heir.symbol):
                    if not ((base := self.class_for(symbol)) is None or not all((symbol in self.own_holders_of(name) for name in inherited))):
                        return () if symbol in self.ancestors_of(restater.symbol) else ((base, restater, (*(ordered := tuple((name for name in base.own_dataclass_field_names or () if name in inherited))), *(name for name in inherited if name not in ordered))),)
        return ()

    def _field_order_receipts(self, owner: CompactIndexedClass, owner_fields: Sequence[str], *, keyword_only_route: bool, composers: Sequence[str]) -> tuple[Receipt, ...]:
        moved = frozenset(owner_fields)
        reordered: list[str] = []
        unknown: list[str] = []
        for symbol in composers:
            if (composer := self.class_for(symbol)) is None:
                continue
            if (own := composer.own_dataclass_field_names) is None:
                unknown.append(composer.qualname)
                continue
            kept = [name for name in own if name in moved]
            if tuple(own[:len(kept)]) != tuple((name for name in owner_fields if name in kept)) or composer.dataclass_declaration.moves_keyword_only_field(moved):
                reordered.append(symbol)
        reordered_names = [indexed_class.qualname for symbol in reordered if (indexed_class := self.class_for(symbol)) is not None]
        receipts = []
        if reordered and keyword_only_route:
            receipts.append(ReorderingReceipt(OwnerReceiptKind.KEYWORD_ONLY_COMPOSITION, f'composing `{owner.qualname}` reorders the dataclass fields of ' + ', '.join((f'`{name}`' for name in reordered_names)) + ', so the owner and they become keyword-only; their repr and field order change', (_location(owner),), count=len(reordered), reordered=tuple(reordered)))
            if (read := self.field_order_read(reordered)) is not None:
                receipts.append(Receipt(OwnerReceiptKind.FIELD_ORDER_READ, read, (_location(owner),)))
            constructed = {member: locations for symbol in composers if (composer := self.class_for(symbol)) is not None and composer.dataclass_declaration.has_positional_init_field() for member in (symbol, *self.descendants_of(symbol)) if (locations := self.positional_constructions_of(member))}
            if (positional := tuple((location for locations in constructed.values() for location in locations))):
                receipts.append(KeywordCuredReceipt(OwnerReceiptKind.POSITIONAL_CONSTRUCTION, f'{len(positional)} construction(s) of a reordered composer or a descendant bind fields by position', positional[:4], count=len(positional), constructed=tuple(constructed)))
        elif reordered:
            receipts.append(Receipt(OwnerReceiptKind.FIELD_ORDER_CHANGED, f'composing `{owner.qualname}` reorders the dataclass fields of ' + ', '.join((f'`{name}`' for name in reordered_names)) + ": the block is not their leading fields in the owner's order", (_location(owner),), count=len(reordered)))
        if unknown:
            receipts.append(Receipt(OwnerReceiptKind.FIELD_ORDER_CHANGED, 'the field order of ' + ', '.join((f'`{name}`' for name in unknown)) + ' is unknown, so composing leaves it unproved', (_location(owner),), count=len(unknown)))
        return tuple(receipts)

    def _construction_receipts(self, owner: CompactIndexedClass, added: Sequence[str], affected: Sequence[str]) -> tuple[Receipt, ...]:
        if not added or not owner.dataclass_declaration.generates_construction:
            return ()
        receipts: list[Receipt] = []
        required = [name for name in added if name in self.required_fields]
        built = tuple((location for symbol in affected for location in self.constructions_of(symbol)))
        if required and built:
            receipts.append(Receipt(OwnerReceiptKind.CONSTRUCTION_CHANGED, f"adding required field(s) {', '.join((f'`{name}`' for name in required))} to `{owner.qualname}` breaks {len(built)} construction(s) of it or its descendants", built[:4], count=len(built)))
        constructed = {symbol: locations for symbol in affected if (locations := self.positional_constructions_of(symbol))}
        if (positional := tuple((location for locations in constructed.values() for location in locations))):
            receipts.append(KeywordCuredReceipt(OwnerReceiptKind.CONSTRUCTION_CHANGED, f'{len(positional)} construction(s) of `{owner.qualname}` or its descendants bind fields by position; added fields would shift them', positional[:4], count=len(positional), constructed=tuple(constructed)))
        return tuple(receipts)

    def _widened_receipts(self, owner: CompactIndexedClass, held: Sequence[str]) -> tuple[Receipt, ...]:
        missing = [name for name in self.block if name not in held]
        composers = sorted(set(self.descendants_of(owner.symbol)) - {self.first.symbol, self.second.symbol})
        return () if not missing or not composers else (Receipt(OwnerReceiptKind.OTHER_DESCENDANT, f"adding {', '.join((f'`{name}`' for name in missing))} to `{owner.qualname}` gives its {len(composers)} other descendant(s) those declarations: " + ', '.join((f'`{symbol}`' for symbol in composers[:4])), tuple((_location(indexed_class) for symbol in composers[:4] if (indexed_class := self.class_for(symbol)) is not None)), count=len(composers)),)

    def _brought_receipts(self, owner: CompactIndexedClass) -> tuple[Receipt, ...]:
        return () if not (brought := sorted(self._brought_names((owner.symbol,)))) else (Receipt(OwnerReceiptKind.BRINGS_DECLARATIONS, f'composing `{owner.qualname}` gives both classes {len(brought)} declaration(s) neither makes: ' + ', '.join((f'`{name}`' for name in brought[:6])), (_location(owner),), count=len(brought)), Receipt(OwnerReceiptKind.OWNER_NOT_CONTAINED, f'`{owner.qualname}` declares more than the block; composition is proved only for an owner whose whole body each composer restates', (_location(owner),)))

    def _hoist_restaters(self, required: Sequence[str], hoisted: Sequence[str]) -> tuple[str, ...]:
        return tuple(sorted(frozenset.intersection(*(self.own_holders_of(name) for name in hoisted)) - set(required)))

    def _whole_block_restaters(self) -> tuple[str, ...]:
        return () if not self.block else tuple(sorted(frozenset.intersection(*(self.own_holders_of(name) for name in self.block)) - {self.first.symbol, self.second.symbol}))

    def _co_restaters(self) -> tuple[str, ...]:
        kept, _ = self._frozenness_split((self.first.symbol, self.second.symbol), self._whole_block_restaters(), self.block)
        return kept

    def _frozenness_of(self, symbol: str) -> DataclassFrozenness:
        return DataclassFrozenness.UNKNOWN if (indexed_class := self.class_for(symbol)) is None else indexed_class.dataclass_declaration.frozenness

    def _frozenness_split(self, required: Sequence[str], optional: Sequence[str], moved: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        frozenness = tuple((self._frozenness_of(symbol) for symbol in required))
        return (tuple(optional), ()) if not self.block_fields & frozenset(moved) or not DataclassFrozenness.agree(frozenness) else ((kept := tuple((symbol for symbol in optional if DataclassFrozenness.agree((*frozenness, self._frozenness_of(symbol)))))), tuple((symbol for symbol in optional if symbol not in kept)))

    def _frozenness_receipts(self, required: Sequence[str], optional: Sequence[str], moved: Sequence[str]) -> tuple[Receipt, ...]:
        _, left_out = self._frozenness_split(required, optional, moved)
        receipts: list[Receipt] = []
        if self.block_fields & frozenset(moved) and (not DataclassFrozenness.agree((self._frozenness_of(symbol) for symbol in required))):
            receipts.append(Receipt(OwnerReceiptKind.FROZEN_DIFFERS, 'Python refuses a frozen dataclass with a non-frozen dataclass base and the reverse, so one mixin cannot serve ' + ', '.join((f'`{self._qualname_of(symbol)}` ({self._frozenness_of(symbol)})' for symbol in required)), tuple((_location(indexed_class) for symbol in required if (indexed_class := self.class_for(symbol)) is not None))))
        if left_out:
            receipts.append(Receipt(OwnerReceiptKind.KEEPS_OWN_DECLARATION, ', '.join((f'`{self._qualname_of(symbol)}` ({self._frozenness_of(symbol)})' for symbol in left_out)) + ' also declare(s) the block but cannot compose a dataclass mixin of the other frozenness: it keeps its own declaration', tuple((_location(indexed_class) for symbol in left_out if (indexed_class := self.class_for(symbol)) is not None)), count=len(left_out)))
        return tuple(receipts)

    def _qualname_of(self, symbol: str) -> str:
        return symbol if (indexed_class := self.class_for(symbol)) is None else indexed_class.qualname

    def _restater_receipts(self, restaters: Sequence[str]) -> tuple[Receipt, ...]:
        return () if not restaters else (Receipt(OwnerReceiptKind.ALSO_RESTATED_BY, f'{len(restaters)} other class(es) restate the whole block and would compose it too: ' + ', '.join((f'`{symbol}`' for symbol in restaters[:4])), tuple((_location(indexed_class) for symbol in restaters[:4] if (indexed_class := self.class_for(symbol)) is not None)), count=min(len(restaters), SERVED_CONSUMER_CAP)),)

    def _holding_receipts(self, owner: CompactIndexedClass, held: Sequence[str]) -> tuple[Receipt, ...]:
        return () if not held else (Receipt(OwnerReceiptKind.HOLDS_DECLARATION, f'`{owner.qualname}` already declares {len(held)} of the {len(self.block)} block declarations identically: ' + ', '.join((f'`{name}`' for name in held)), (_location(owner),), count=len(held)),)

    def _consumer_receipts(self, owner: CompactIndexedClass) -> tuple[Receipt, ...]:
        return () if not (served := sorted(self.consumers_of(owner) & (self.consumers_of(self.first) | self.consumers_of(self.second)))) else (Receipt(OwnerReceiptKind.SERVES_CONSUMER, f'{len(served)} consumer(s) already use `{owner.qualname}` and one of the classes: ' + ', '.join((f'`{consumer}`' for _path, consumer in served[:4])), tuple((self.use_locations(owner)[key] for key in served[:4])), count=min(len(served), SERVED_CONSUMER_CAP)),)

    def _conflict_receipts(self, owner: CompactIndexedClass) -> tuple[Receipt, ...]:
        return () if not (conflicting := tuple((name for name in self.block if self.declares_differently(owner.symbol, name)))) else (Receipt(OwnerReceiptKind.CONFLICTING_DECLARATION, f'`{owner.qualname}` already declares ' + ', '.join((f'`{name}`' for name in conflicting)) + ' with a different answer', (_location(owner),), count=len(conflicting)),)

    def _placement(self, anchor_module: str) -> tuple[str, type[NewMixinOwner], int, int, tuple[Receipt, ...]]:
        imports, cycles, receipts = self._import_receipts(anchor_module, ())
        blocking_kinds = (OwnerReceiptKind.CYCLE_CREATED, OwnerReceiptKind.EXTERNAL_DEPENDENCY_ADDED, OwnerReceiptKind.CROSS_PACKAGE_EDGE_ADDED)
        if (blocking := next((receipt for receipt in receipts if receipt.kind in blocking_kinds), None)) is None:
            return (anchor_module, NewMixinOwner, imports, cycles, receipts)
        composer_modules = self._composer_modules()
        importers = ', '.join((f'`{module}`' for module in composer_modules))
        reads = frozenset((_module for anchor in tuple((indexed for indexed in self.pair if indexed.module_name == anchor_module))[:1] for declaration in anchor.body_declarations if declaration.name in self.block for _name, qualified in declaration.bindings if (_module := self.imports.module_of(qualified)) is not None))
        if (lower := (None if (leaking_reads := tuple(sorted((read for read in reads if any((self.imports.introduced_external_roots(importer, read) for importer in composer_modules)))))) else self.imports.shared_lower_module(composer_modules, reads))) is not None:
            lower_imports, lower_cycles, lower_receipts = self._import_receipts(lower.module, ())
            if not any((receipt.kind in blocking_kinds for receipt in lower_receipts)):
                return (lower.module, NewMixinOwner, lower_imports, lower_cycles, (Receipt(OwnerReceiptKind.PLACED_BELOW, f'not in `{anchor_module}`: {blocking.detail}; `{lower.module}` is imported, directly or not, by {importers} and imports none of them', ()), *lower_receipts))
        if blocking.kind is OwnerReceiptKind.CROSS_PACKAGE_EDGE_ADDED:
            unplaced = Receipt(OwnerReceiptKind.CROSS_PACKAGE_EDGE_ADDED, f'not in `{anchor_module}`: {blocking.detail}; no shared module below {importers} avoids introducing a new package edge — either extract into a lower package both already import or decline coincidental names', ())
            return (anchor_module, NewMixinOwner, imports, cycles, (*receipts, unplaced))
        package = common_package(composer_modules)
        if (pinned := self.imports.pinning_reads(composer_modules, reads)):
            unplaced = Receipt(OwnerReceiptKind.CYCLE_CREATED, f'not in `{anchor_module}`: {blocking.detail}; and the block reads names from ' + ', '.join((f'`{module}`' for module in pinned)) + f', which no module below {importers} can import without a cycle', ())
            return (anchor_module, NewMixinOwner, imports, cycles, (*receipts, unplaced))
        if leaking_reads:
            unplaced = Receipt(OwnerReceiptKind.EXTERNAL_DEPENDENCY_ADDED, f'not in `{anchor_module}`: {blocking.detail}; and the block reads names from ' + ', '.join((f'`{module}`' for module in leaking_reads)) + ', which would still introduce third-party dependencies', ())
            return (anchor_module, NewMixinOwner, imports, cycles, (*receipts, unplaced))
        if package:
            placed = Receipt(OwnerReceiptKind.PLACED_BELOW, f'not in `{anchor_module}`: {blocking.detail}; no module that {importers} all import avoids it, so a new module of `{package}`, which only they import, declares it', ())
            return (package, NewModuleMixinOwner, len(composer_modules), 0, (placed, Receipt(OwnerReceiptKind.IMPORT_ADDED, f'{importers} would import the new module of `{package}`', (), count=len(composer_modules))))
        unplaced_kind = blocking.kind
        unplaced = Receipt(unplaced_kind, f"no module that {importers} all import avoids {('the cycle' if unplaced_kind is OwnerReceiptKind.CYCLE_CREATED else 'the third-party dependency leak')}, and they share no package to hold a new one", ())
        return (anchor_module, NewMixinOwner, imports, cycles, (*receipts, unplaced))

    def _hoist_placement(self, base: CompactIndexedClass, hoist_composer_modules: tuple[str, ...], hoisted: tuple[str, ...], *, outer_module: str, outer_is_existing_module: bool, composer_modules: tuple[str, ...]) -> tuple[str | None, tuple[Receipt, ...]]:
        hoist_users = tuple(dict.fromkeys((base.module_name, *hoist_composer_modules)))
        rest_importers = tuple((mod for mod in composer_modules if mod != outer_module))

        def direct_cycles_for(candidate: str) -> tuple[str, ...]:
            return tuple((mod for mod in hoist_users if mod != candidate and self.imports.reaches(candidate, mod)))

        def external_leaks_for(candidate: str) -> tuple[str, ...]:
            return tuple((mod for mod in hoist_users if mod != candidate and self.imports.introduced_external_roots(mod, candidate)))

        def package_edges_for(candidate: str) -> tuple[tuple[str, tuple[str, str]], ...]:
            return tuple(((mod, edge) for mod in hoist_users if mod != candidate and (edge := self.imports.introduced_package_edge(mod, candidate)) is not None))

        def cross_step_cycle_for(candidate: str) -> bool:
            if candidate == outer_module:
                return False
            importers = tuple((mod for mod in hoist_users if mod != candidate))
            return any(((rest_mod == candidate or self.imports.reaches(rest_mod, candidate)) and (outer_module == hoist_mod or self.imports.reaches(outer_module, hoist_mod)) for rest_mod in rest_importers for hoist_mod in importers))

        def has_placement_obstacle(candidate: str) -> bool:
            return any((direct_cycles_for(candidate), external_leaks_for(candidate), package_edges_for(candidate), cross_step_cycle_for(candidate)))
        base_direct = direct_cycles_for(base.module_name)
        base_ext = external_leaks_for(base.module_name)
        base_pkg = package_edges_for(base.module_name)
        if not has_placement_obstacle(base.module_name):
            return (None, ())
        hoisted_set = frozenset(hoisted)
        hoist_reads = frozenset((module for declaration in base.body_declarations if declaration.name in hoisted_set for _name, qualified in declaration.bindings if (module := self.imports.module_of(qualified)) is not None))

        def candidate_is_cycle_free(candidate: str) -> bool:
            return False if has_placement_obstacle(candidate) else not any((read_mod != candidate and self.imports.reaches(read_mod, candidate) for read_mod in hoist_reads))
        if outer_is_existing_module and outer_module != base.module_name and candidate_is_cycle_free(outer_module):
            return (outer_module, (Receipt(OwnerReceiptKind.PLACED_BELOW, f'hoisted mixin moves from `{base.module_name}` to `{outer_module}` to avoid closing an import cycle', (_location(base),)),))
        if (lower := self.imports.shared_lower_module(hoist_users, hoist_reads)) is not None and candidate_is_cycle_free(lower.module):
            return (lower.module, (Receipt(OwnerReceiptKind.PLACED_BELOW, f'hoisted mixin moves from `{base.module_name}` to `{lower.module}` to avoid closing an import cycle', (_location(base),)),))
        if base_direct:
            return (None, (Receipt(OwnerReceiptKind.CYCLE_CREATED, f'hoisting out of `{base.module_name}` makes ' + ', '.join((f'`{mod}`' for mod in base_direct)) + f' import `{base.module_name}`, which already reaches them, and no shared lower module avoids the cycle', (_location(base),)),))
        if base_ext:
            return (None, (Receipt(OwnerReceiptKind.EXTERNAL_DEPENDENCY_ADDED, f'hoisting out of `{base.module_name}` makes ' + ', '.join((f'`{mod}`' for mod in base_ext)) + f' import `{base.module_name}`, introducing third-party dependencies, and no shared lower module avoids it', (_location(base),)),))
        if base_pkg:
            return (None, (Receipt(OwnerReceiptKind.CROSS_PACKAGE_EDGE_ADDED, f'hoisting out of `{base.module_name}` would introduce cross-package edge(s) ' + '; '.join((f'`{src}` -> `{dst}` (via `{mod}`)' for mod, (src, dst) in base_pkg)) + ', and no shared lower module avoids it', (_location(base),)),))
        hoist_importers = tuple((mod for mod in hoist_users if mod != base.module_name))
        return (None, (Receipt(OwnerReceiptKind.CYCLE_CREATED, f'hoisting out of `{base.module_name}` makes ' + ', '.join((f'`{mod}`' for mod in hoist_importers)) + f' import `{base.module_name}`, so declaring the second mixin in `{outer_module}` would close an import cycle', (_location(base),)),))

    def _import_receipts(self, module_name: str, owners: Sequence[CompactIndexedClass]) -> tuple[int, int, tuple[Receipt, ...]]:
        importers = self._composer_modules()
        needed = tuple((importer for importer in importers if not self.imports.imports_directly(importer, module_name)))
        cycles = tuple((importer for importer in needed if self.imports.reaches(module_name, importer)))
        external_leaks = tuple(((importer, extra) for importer in needed if (extra := self.imports.introduced_external_roots(importer, module_name))))
        package_edges = tuple(((importer, edge) for importer in needed if (edge := self.imports.introduced_package_edge(importer, module_name)) is not None))
        receipts: list[Receipt] = []
        if tuple((importer for importer in importers if importer not in needed)) and (not needed):
            receipts.append(Receipt(OwnerReceiptKind.ALREADY_IMPORTED, f"both classes' modules already are or import `{module_name}`", tuple((_location(owner) for owner in owners))))
        if needed:
            receipts.append(Receipt(OwnerReceiptKind.IMPORT_ADDED, f"{', '.join((f'`{importer}`' for importer in needed))} would import `{module_name}`", (), count=len(needed)))
        if cycles:
            receipts.append(Receipt(OwnerReceiptKind.CYCLE_CREATED, f'`{module_name}` already imports, directly or not, ' + ', '.join((f'`{importer}`' for importer in cycles)) + ': the new import closes a cycle', (), count=len(cycles)))
        if external_leaks:
            receipts.append(Receipt(OwnerReceiptKind.EXTERNAL_DEPENDENCY_ADDED, f'importing `{module_name}` would introduce third-party dependency ' + '; '.join((f"{', '.join((f'`{root}`' for root in extra))} into `{importer}`" for importer, extra in external_leaks)), (), count=len(external_leaks)))
        if package_edges:
            receipts.append(Receipt(OwnerReceiptKind.CROSS_PACKAGE_EDGE_ADDED, f'importing `{module_name}` would introduce a new package dependency edge ' + '; '.join((f'`{src}` -> `{dst}` (via `{importer}`)' for importer, (src, dst) in package_edges)), (), count=len(package_edges)))
        return (len(needed), len(cycles), tuple(receipts))
CandidateT = TypeVar('CandidateT', bound=OwnerCandidate)

def ranked(candidates: Iterable[CandidateT]) -> tuple[CandidateT, ...]:
    candidates = tuple(candidates)
    permitted = [candidate for candidate in candidates if candidate.permitted]
    top = max((candidate.log_odds for candidate in permitted), default=0.0)
    mass = sum((math.exp(candidate.log_odds - top) for candidate in permitted))
    return tuple(sorted((replace(candidate, confidence=round(math.exp(candidate.log_odds - top) / mass, 4) if candidate.permitted else 0.0) for candidate in candidates), key=lambda candidate: (-candidate.confidence, -candidate.log_odds, candidate.candidate_id)))

def _location(indexed_class: CompactIndexedClass) -> SourceLocation:
    return SourceLocation(indexed_class.file_path, indexed_class.line, indexed_class.qualname)
__all__ = ('BlockOwnerQuestion', 'ExistingClassOwner', 'ComposeExistingOwner', 'ModuleImportGraph', 'HoldSourceOwner', 'NewMixinOwner', 'NewModuleMixinOwner', 'DeleteAndRedirectOwner', 'OwnerCandidate', 'OwnerCost', 'Receipt', 'OwnerReceiptKind', 'SharedBaseOwner', 'ranked')
