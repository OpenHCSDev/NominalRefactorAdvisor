from __future__ import annotations

from abc import ABC
from typing import ClassVar

from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.registry_identity import class_name_registry_key
from nominal_refactor_advisor.semantic_match import loaded_nominal_descendants
from nominal_refactor_advisor.stage_proof import (
    ImportScopeStages,
    OperationCertifiedStages,
    RescannedStages,
    StageProof,
)


class RefactorConcept(ABC):
    """Nominal refactor semantics inherited by executable declarations."""

    stage_proof: ClassVar[type[StageProof]] = RescannedStages
    search_nice: ClassVar[int] = 15

    @classmethod
    def concept_key(cls) -> str:
        return class_name_registry_key(cls.__name__.removesuffix("Concept"), cls)

    @classmethod
    def trajectory_depth(cls, target_count: int, declared: int) -> int:
        """The stage budget a goal run proves within; the declared one by default."""

        return declared

    @classmethod
    def declaration_types(cls) -> tuple[type[RefactorConcept], ...]:
        """Return pure concept declarations without cataloging execution classes."""

        descendants = frozenset(loaded_nominal_descendants(cls))
        declarations: set[type[RefactorConcept]] = {cls}
        while True:
            discovered = {
                candidate
                for candidate in descendants
                if candidate not in declarations
                and all(base in declarations for base in candidate.__bases__)
            }
            if not discovered:
                break
            declarations.update(discovered)
        declarations_by_key = UniqueIdentityIndexAuthority.declarations_by_handle(
            declarations,
            lambda declaration: declaration.concept_key(),
        )
        return tuple(declarations_by_key[key] for key in sorted(declarations_by_key))

    @classmethod
    def declaration_for_key(cls, key: str) -> type[RefactorConcept]:
        """Resolve one exact declaration from the declaration-derived key view."""

        declarations_by_key = UniqueIdentityIndexAuthority.declarations_by_handle(
            cls.declaration_types(),
            lambda declaration: declaration.concept_key(),
        )
        try:
            return declarations_by_key[key]
        except KeyError as error:
            raise ValueError(f"Unknown refactor concept {key!r}") from error

    @classmethod
    def leaf_concept_for_declaration(
        cls,
        declaration_type: type[RefactorConcept],
    ) -> type[RefactorConcept]:
        concepts = tuple(
            concept
            for concept in cls.declaration_types()
            if issubclass(declaration_type, concept)
        )
        leaves = tuple(
            concept
            for concept in concepts
            if not any(
                other is not concept and issubclass(other, concept)
                for other in concepts
            )
        )
        if len(leaves) != 1:
            raise TypeError(
                f"{declaration_type.__name__} must inherit exactly one leaf "
                "RefactorConcept"
            )
        return leaves[0]


class NominalBoundaryConcept(RefactorConcept):
    """Select SSOT authority-boundary findings for nominal extraction."""


class SemanticCarrierConcept(NominalBoundaryConcept):
    """Replace structurally repeated data movement with nominal ownership."""


class CallMappingAuthorityConcept(NominalBoundaryConcept):
    """Move repeated call argument mapping behind its nominal owner."""


class ConstructorKwargCollapseConcept(
    SemanticCarrierConcept,
    CallMappingAuthorityConcept,
):
    """Collapse repeated constructor keyword projections behind an authority."""


class ConstructorKwargCarrierProjectionConcept(ConstructorKwargCollapseConcept):
    """Derive constructor keywords through a nominal carrier authority."""


class TupleDictReturnNominalizationConcept(SemanticCarrierConcept):
    """Replace anonymous tuple or mapping results with nominal ownership."""


class DataclassPayloadProjectionConcept(TupleDictReturnNominalizationConcept):
    """Derive payload items from a dataclass declaration."""


class DerivedProjectionConcept(NominalBoundaryConcept):
    """Derive a repeated projection from its existing nominal authority."""


class ClassFamilyAuthorityConcept(NominalBoundaryConcept):
    """Establish a class-family authority for shared behavior or collection views."""


class AutoRegisterConcept(ClassFamilyAuthorityConcept):
    """Replace registration mirrors with nominal automatic registration."""


class AutoRegisterClassRegistryConcept(AutoRegisterConcept):
    """Derive a class registry from registered class declarations."""


class AutoRegisterStrategyFamilyConcept(AutoRegisterConcept):
    """Replace closed dispatch with an automatically registered strategy family."""


class AutoRegisterMroOrderingConcept(AutoRegisterConcept):
    """Derive registered-family precedence from a declared MRO composition."""


class ClassBodyCompositionConcept(ClassFamilyAuthorityConcept):
    """Declare a restated class body once, in the class that owns it."""

    search_nice = 0


class RestatedBaseConcept(ClassFamilyAuthorityConcept):
    """Drop a base another base of the same class already supplies."""


class PrefixedCapabilityClassConcept(ClassFamilyAuthorityConcept):
    """Strip a concrete consumer prefix from a general capability class so its name matches its scope."""


class RepeatedLeafMixinConcept(ClassFamilyAuthorityConcept):
    """Hoist a capability mixin repeated on leaf subclasses onto their shared owning base."""


class PartialSiblingCapabilityConcept(ClassFamilyAuthorityConcept):
    """Make a dedicated sibling capability mixin inherit its shared owning base so leaves stop repeating both bases."""


class ForgottenCapabilityConcept(ClassFamilyAuthorityConcept):
    """Hoist a capability mixin nearly every family member inherits onto the family base, so the members that forgot it get it and future members cannot forget it."""


class UnreadCapabilityMarkerConcept(ClassFamilyAuthorityConcept):
    """Delete an empty capability marker class that nothing queries and drop it from subclass base lists."""


class RestatedOverrideConcept(ClassFamilyAuthorityConcept):
    """Delete a member that restates the declaration its class would inherit."""


class SiblingOverrideConcept(ClassFamilyAuthorityConcept):
    """Lift a member several sibling subclasses override identically onto the shared ancestor that owns it."""


class SiblingOverrideStepConcept(ClassFamilyAuthorityConcept):
    """Hoist shared leading or trailing steps of sibling overrides into a template method on their shared ancestor."""


class TypeTestDispatchConcept(ClassFamilyAuthorityConcept):
    """Push a type test on a scanned class family onto a polymorphic method of that family."""


class ConstantSubtypeAnswerConcept(ClassFamilyAuthorityConcept):
    """Push branches on a family's constant subtype answer onto polymorphic methods of that family."""


class HiddenImportPromotionConcept(NominalBoundaryConcept):
    """Move a guarded or function-local import that closes no load-time cycle to
    its module's top."""

    stage_proof = ImportScopeStages


class ForeignFamilyRoutingConcept(ClassFamilyAuthorityConcept):
    """Route type tests on foreign classes through one declared family."""


class OptionalAstFieldDecoderConcept(ClassFamilyAuthorityConcept):
    """Route absence probes of an optional ast field through its boundary decoder."""

    search_nice = 5


class ThreadedAbsenceFamilyConcept(ClassFamilyAuthorityConcept):
    """Replace a threaded optional parameter with a held/absent nominal family."""


class ZeroOneTupleFamilyConcept(ClassFamilyAuthorityConcept):
    """Replace a 0/1 tuple return with a held/absent nominal family."""


class OwnStateBranchAnswerConcept(ClassFamilyAuthorityConcept):
    """Split a frozen record's derived bool state into a subtype and push consumer branches onto it."""


class SemanticOverlapMethodConcept(ClassFamilyAuthorityConcept):
    """Hoist identical sibling method skeletons onto their common base with ClassVar residue."""


class LatentImplementationRosterConcept(ClassFamilyAuthorityConcept):
    """Derive a manual class-family roster directly from its family registry authority."""


class CollectionProjectionPropertyFamilyConcept(NominalBoundaryConcept):
    """Replace repeated collection-attribute projection properties with one reusable descriptor."""


class NamedAttributeConcept(NominalBoundaryConcept):
    """Replace provably-present literal getattr calls with direct attribute access."""


class SilentExceptionFallbackConcept(NominalBoundaryConcept):
    """Narrow pure-import broad except handlers and unwrap provably-present EAFP attribute guards."""


class TypeErasedParameterConcept(NominalBoundaryConcept):
    """Tighten a type-erased `object`/`Any` parameter annotation to its asserted nominal class."""


class AbsentAttributeProbeConcept(NominalBoundaryConcept):
    """Fold or remove `getattr`/`hasattr`/`vars().get` probes whose target attribute is provably absent."""


class ManualWireCodecConcept(NominalBoundaryConcept):
    """Derive dataclass `to_wire`/`from_wire`/`_coerce_wire_field` from `WireRecord`/`CoercedWireRecord`."""


class SubclassLookupFamilyConcept(ClassFamilyAuthorityConcept):
    """Migrate a `__subclasses__()` key-scanning class family to `DeclaredFamily`."""


class HandRolledRegistrationConcept(ClassFamilyAuthorityConcept):
    """Replace hand-rolled `__init_subclass__` mapping/list registries with `AutoRegisterMeta` or `DeclaredFamily`."""


class TestContractInheritanceConcept(NominalBoundaryConcept):
    """Declare nominal inheritance of a stateless production contract on a conforming test class."""


class DomainDesignSourceChangeConcept(NominalBoundaryConcept):
    """Route open domain-modeling and boundary-design findings to explicit source changes."""


class CatchRaisedFamilyErrorConcept(NominalBoundaryConcept):
    """Catch the error a family member lookup raises instead of a `KeyError` it never does."""


class ExactKeySetConcept(NominalBoundaryConcept):
    """Derive a literal key-set comparison directly from its owning dataclass or DeclaredFamily."""


class UnmodeledRecordShapeConcept(NominalBoundaryConcept):
    """Extract a declared frozen dataclass for closed read-only raw mapping accesses."""


class MappingReadDecodeConcept(NominalBoundaryConcept):
    """Decode raw mapping reads into the already-declared nominal dataclass at the boundary."""


class OmittedOptionalCapabilityArgConcept(NominalBoundaryConcept):
    """Forward an already-bound capability argument omitted at a class helper call site."""


class SeveredCooperativeSuperConcept(NominalBoundaryConcept):
    """Restore cooperative `super()` chaining when a subclass override severs an inherited cooperative mixin."""


class SiblingOverrideBlockConcept(NominalBoundaryConcept):
    """Extract a repeated chained computation block across sibling method overrides into one shared helper."""


class OwnerDefaultLiteralOverrideConcept(NominalBoundaryConcept):
    """Drop redundant or bare-literal call-site overrides of an owner class's declared default constant."""


class CoincidentSpellingConcept(NominalBoundaryConcept):
    """Name the owning family's member in every declared-name comparison of one consumer."""


class ErasedDecodeRecordConcept(NominalBoundaryConcept):
    """Type an erased private decode record from proved behaviour-preserving consumer coercions."""


class RepeatedLiteralRosterConcept(NominalBoundaryConcept):
    """Derive or hoist an immutable repeated string literal roster into one declaration."""


class RepeatedModuleExpressionConcept(NominalBoundaryConcept):
    """Reuse one declared module-level constant in place of a repeated composite module expression."""


class ForeignAdapterBindChainConcept(ClassFamilyAuthorityConcept):
    """Fold per-class bindings of foreign nodes into one declared adapter family."""


class StaticProjectionAdapterConcept(ClassFamilyAuthorityConcept):
    """Answer a static projection class's questions from one declared adapter family."""


class LegacyPathErasureConcept(NominalBoundaryConcept):
    """Delete an old path once its replacement owns the behavior."""


class FalseDistinctionErasureConcept(NominalBoundaryConcept):
    """Delete a distinction the code then treats identically."""

    search_nice = 0


class ForwarderInlineConcept(NominalBoundaryConcept):
    """Read the held object directly where a facade only forwarded to it."""

    search_nice = 5


class AttributeAliasMethodConcept(NominalBoundaryConcept):
    """Read an aliased attribute directly, or lift a repeated alias onto its shared base."""

    search_nice = 5


class DeadModuleDissolutionConcept(NominalBoundaryConcept):
    """Delete a module nothing imports, its consumers following the owners of its names."""


class DeclarationReferenceConcept(NominalBoundaryConcept):
    """Write a spelled declaration as the reference it spells."""


class HiddenImportCutConcept(NominalBoundaryConcept):
    """Move the declarations a cycle-closing hidden import reads down below its
    reader, so the import loads with no cycle."""


class LayeringViolationConcept(NominalBoundaryConcept):
    """Move a declaration placed above the composition-root layer that reads it
    down into that layer, so the layer loads nothing built on it."""


class PackageMoveConcept(RefactorConcept):
    """Move each flat module into the package a destination table declares for it."""

    stage_proof = OperationCertifiedStages

    @classmethod
    def trajectory_depth(cls, target_count: int, declared: int) -> int:
        """Each flat module takes at most a relocate and a dissolve: two stages."""

        return max(declared, 2 * target_count)


class DeadPrivateFunctionConcept(RefactorConcept):
    """Delete an unreferenced undecorated top-level private helper."""
