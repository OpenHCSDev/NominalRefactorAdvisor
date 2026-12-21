"""Canonical declaration-owned structural pattern semantics."""

from __future__ import annotations

from enum import IntEnum

from nominal_refactor_advisor.taxonomy import CapabilityTag


def _pattern(
    stable_id: int,
    *,
    display_name: str,
    required_relation: str,
    witness_capabilities: tuple[CapabilityTag, ...],
    is_micro_split: bool = False,
) -> tuple[object, ...]:
    """Package one enum member declaration without creating another authority."""

    return stable_id, display_name, required_relation, witness_capabilities, is_micro_split


class PatternId(IntEnum):
    """Stable pattern identity and the relation its evidence must establish."""

    NOMINAL_BOUNDARY = _pattern(
        stable_id=1,
        display_name="Nominal Boundary Over Sentinel Simulation",
        required_relation=(
            "Role identity is owned by an explicit nominal declaration rather than "
            "a sentinel or naming convention."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
            CapabilityTag.PROVENANCE,
        ),
    )

    DISCRIMINATED_UNION = _pattern(
        stable_id=2,
        display_name="Discriminated Union Enumeration",
        required_relation=(
            "An exhaustive variant set has one closed nominal owner from which "
            "enumeration and discrimination are derived."
        ),
        witness_capabilities=(
            CapabilityTag.ENUMERATION,
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    CLOSED_FAMILY_DISPATCH = _pattern(
        stable_id=3,
        display_name="Closed-Family O(1) Dispatch",
        required_relation=(
            "A closed dispatch axis and its behaviour are owned by declarations "
            "with injective nominal keys."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.AUTHORITATIVE_DISPATCH,
        ),
    )

    CONFIG_CONTRACTS = _pattern(
        stable_id=4,
        display_name="Polymorphic Configuration Contracts",
        required_relation=(
            "Each configuration family declares the interface required by its "
            "consumers, including fail-loud unsupported operations."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    SHARED_ALGORITHM_AUTHORITY = _pattern(
        stable_id=5,
        display_name="Shared Algorithm Authority",
        required_relation=(
            "Shared non-orthogonal orchestration has one nominal algorithm owner; "
            "orthogonal variation remains independently composable through MRO."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    AUTO_REGISTER_META = _pattern(
        stable_id=6,
        display_name="Auto-Registration Metaclass",
        required_relation=(
            "Semantic family membership is derived from class declarations by one "
            "owner that enforces key uniqueness and inheritance semantics."
        ),
        witness_capabilities=(
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
        ),
    )

    TYPE_LINEAGE = _pattern(
        stable_id=7,
        display_name="Type Transformation With Lineage",
        required_relation=(
            "Generated and source types retain an explicit, reversible nominal "
            "lineage with inspectable provenance."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.PROVENANCE,
            CapabilityTag.BIDIRECTIONAL_NORMALIZATION,
        ),
    )

    DUAL_AXIS_RESOLUTION = _pattern(
        stable_id=8,
        display_name="Dual-Axis Resolution",
        required_relation=(
            "Scope precedence and type precedence are represented together and "
            "resolution returns the declaration that supplied the value."
        ),
        witness_capabilities=(
            CapabilityTag.DUAL_AXIS_RESOLUTION,
            CapabilityTag.PROVENANCE,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    VIRTUAL_MEMBERSHIP = _pattern(
        stable_id=9,
        display_name="Custom isinstance for Virtual Membership",
        required_relation=(
            "A runtime interface claim has an explicit, inspectable class-level "
            "membership owner."
        ),
        witness_capabilities=(
            CapabilityTag.VIRTUAL_MEMBERSHIP,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    DYNAMIC_INTERFACE = _pattern(
        stable_id=10,
        display_name="Dynamic Interface Generation",
        required_relation=(
            "Generated interface identities have a nominal owner even when their "
            "structural content is not stable."
        ),
        witness_capabilities=(
            CapabilityTag.GENERATED_INTERFACE_IDENTITY,
            CapabilityTag.VIRTUAL_MEMBERSHIP,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    SENTINEL_TYPE_MARKER = _pattern(
        stable_id=11,
        display_name="Sentinel Type Capability Marker",
        required_relation=(
            "A payload-free capability marker has unique nominal identity and one "
            "declared meaning."
        ),
        witness_capabilities=(
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    TYPE_NAMESPACE_INJECTION = _pattern(
        stable_id=12,
        display_name="Dynamic Method Injection Into Type Namespace",
        required_relation=(
            "Behaviour shared by present and future instances is owned by the type "
            "namespace rather than copied onto instances."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_TYPE_NAMESPACE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    BIDIRECTIONAL_LOOKUP = _pattern(
        stable_id=13,
        display_name="Bidirectional Type Lookup",
        required_relation=(
            "Forward and reverse companion-type lookup are projections of one "
            "bijection-enforcing authority."
        ),
        witness_capabilities=(
            CapabilityTag.BIDIRECTIONAL_NORMALIZATION,
            CapabilityTag.PROVENANCE,
            CapabilityTag.EXACT_LOOKUP,
        ),
    )

    AUTHORITATIVE_SCHEMA = _pattern(
        stable_id=14,
        display_name="Authoritative Projection Schema",
        required_relation=(
            "Repeated record and export mappings are derived from one declared "
            "schema or constructor authority."
        ),
        witness_capabilities=(
            CapabilityTag.UNIT_RATE_COHERENCE,
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
        ),
    )

    STAGED_ORCHESTRATION = _pattern(
        stable_id=15,
        display_name="Staged Orchestration Boundary",
        required_relation=(
            "Distinct orchestration phases have explicit nominal boundaries and "
            "one owner for their sequencing relation."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    AUTHORITATIVE_CONTEXT = _pattern(
        stable_id=16,
        display_name="Authoritative Context Record",
        required_relation=(
            "A semantic parameter family and its provenance have one nominal "
            "carrier across participating call sites."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    NOMINAL_STRATEGY_FAMILY = _pattern(
        stable_id=17,
        display_name="Nominal Strategy Family",
        required_relation=(
            "Each member of a closed behaviour axis satisfies one nominal call "
            "contract and owns its dispatch identity."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    DESCRIPTOR_DERIVED_VIEW = _pattern(
        stable_id=18,
        display_name="Descriptor-Derived View",
        required_relation=(
            "Derived attributes are access-time projections of one authoritative "
            "field rather than independently synchronised state."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
            CapabilityTag.UNIT_RATE_COHERENCE,
        ),
    )

    NOMINAL_INTERFACE_WITNESS = _pattern(
        stable_id=19,
        display_name="Nominal Interface Witness",
        required_relation=(
            "Structurally confusable implementations expose an explicit nominal "
            "witness for the contract a consumer requires."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    NOMINAL_WITNESS_CARRIER = _pattern(
        stable_id=20,
        display_name="Nominal Witness Carrier Family",
        required_relation=(
            "Shared witness provenance has one nominal carrier while orthogonal "
            "witness roles remain independently composable through MRO."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    LOCAL_VALUE_AUTHORITY = _pattern(
        stable_id=21,
        display_name="Local Value Authority Collapse",
        required_relation=(
            "Shared branch facts are computed once while semantic role names remain "
            "at their assignment and use sites."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    SOURCE_BACKED_DISPATCH_LEAD = _pattern(
        stable_id=22,
        display_name="Source-Backed Dispatch Ownership Lead",
        required_relation=(
            "Original source tests compare literals against one syntactic axis. "
            "Declare the owning family and fold the dispatch onto it."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )

    SOURCE_BACKED_CONDITION_LEAD = _pattern(
        stable_id=23,
        display_name="Source-Backed Condition Factoring Lead",
        required_relation=(
            "One original decision test combines three or more direct boolean terms. "
            "Trace the terms to their owner and collapse into a named method or "
            "rule family while preserving short-circuit order and effects."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )

    SOURCE_BACKED_ROSTER_LEAD = _pattern(
        stable_id=24,
        display_name="Source-Backed Repeated Literal Roster Lead",
        required_relation=(
            "Two original literal containers repeat the same ordered values or "
            "set members in one module. Derive them from the owning family or "
            "hoist them to one shared declaration."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    SOURCE_BACKED_MODULE_EXPRESSION_LEAD = _pattern(
        stable_id=25,
        display_name="Source-Backed Repeated Module Expression Lead",
        required_relation=(
            "One expression computed only from imported-module attributes and "
            "constants is written out at several sites. Declare one shared owner "
            "and import it instead of repeating the expression."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    FOREIGN_TYPE_SWITCH_LEAD = _pattern(
        stable_id=26,
        display_name="Foreign Type Switch Lead",
        required_relation=(
            "Several sites test instances against classes declared outside the "
            "scanned repository, all from one owner module. Declare one "
            "ForeignFamily or ForeignAdapter boundary and route consumers through it."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    FOREIGN_FAMILY_ROUTABLE_FILTER = _pattern(
        stable_id=27,
        display_name="Foreign Family Routable Filter",
        required_relation=(
            "A filter tests exactly the classes a declared foreign family owns, "
            "so the family's own membership test can replace the restated one."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    FOREIGN_ADAPTER_BIND_CHAIN = _pattern(
        stable_id=28,
        display_name="Foreign Adapter Bind Chain",
        required_relation=(
            "An isinstance chain binds the same locals from each class of a "
            "declared adapter family, and every arm expression is the property "
            "the adapter already implements for that class."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    STATIC_PROJECTION_ADAPTER_CALL = _pattern(
        stable_id=29,
        display_name="Static Projection Adapter Call",
        required_relation=(
            "A call of a static projection class asks a question that a "
            "declared adapter family already answers as a property of the same "
            "name, so the call can decode once and read that property."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )

    STRING_KIND_DISPATCH = _pattern(
        stable_id=30,
        display_name="String Dispatch On A Kind",
        required_relation=(
            "One subject is compared against three or more string literals in one "
            "function, so the function restates the membership of a family that "
            "has no declaration."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.PROVENANCE,
        ),
    )
    ATTRIBUTE_ACCESS_BY_NAME = _pattern(
        stable_id=31,
        display_name="Attribute Access By Name",
        required_relation=(
            "A getattr, hasattr, setattr or delattr call names an attribute with "
            "a string literal, or getattr supplies a default, so the call "
            "restates which attributes the receiver's type declares."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    EXACT_KEY_SET = _pattern(
        stable_id=32,
        display_name="Exact Key Set",
        required_relation=(
            "A literal collection of string keys is compared with a mapping's "
            "keys, so the site restates the field list of a record that has no "
            "declaration or whose declaration it does not use."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    FOREIGN_ABSENCE_PROBE = _pattern(
        stable_id=33,
        display_name="Foreign Absence Probe",
        required_relation=(
            "An attribute of another object is compared with None, so the site "
            "restates a state of the other object's type that the type does not "
            "declare as a variant."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    LEGACY_PATH_MARKER = _pattern(
        stable_id=34,
        display_name="Legacy Path Kept Beside Its Replacement",
        required_relation=(
            "A declaration, parameter or warning names itself legacy, "
            "compatibility or deprecated, so the old path is kept alive beside "
            "its replacement."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    DEAD_MODULE = _pattern(
        stable_id=35,
        display_name="Module Nothing Imports",
        required_relation=(
            "No scanned module imports or names this module, and it is not an "
            "entry point declared by the project or by its own main guard."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    FORWARDING_FACADE = _pattern(
        stable_id=36,
        display_name="Forwarding Facade",
        required_relation=(
            "A class holds an object in an attribute and two or more of its "
            "members only forward to that object, so the facade restates the "
            "held class's members and goes stale when the held class changes."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    RESTATED_IDENTITY = _pattern(
        stable_id=37,
        display_name="Restated Identity",
        required_relation=(
            "A string literal equals the name of a declared class, the dotted name "
            "of a scanned module, or a family member's distinct spelling, in a "
            "position that types, compares, passes, returns or imports by it, so "
            "the site holds a second copy of that declaration's identity."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    DUPLICATE_CLASS = _pattern(
        stable_id=38,
        display_name="Duplicate Class",
        required_relation=(
            "Every declaration of one class is a declaration another class "
            "already makes, with the same syntax and the same bindings, so the "
            "class restates a body that exists and is either that class or "
            "should compose it."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    MISSING_MIXIN = _pattern(
        stable_id=39,
        display_name="Missing Mixin",
        required_relation=(
            "Two classes make the same block of declarations and each keeps "
            "declarations of its own, so the block is one capability declared "
            "twice and belongs in one mixin or shared base both compose."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.MRO_ORDERING,
        ),
    )
    CONSTANT_SUBTYPE_ANSWER = _pattern(
        stable_id=40,
        display_name="Constant Subtype Answer",
        required_relation=(
            "Every member of a class family that declares one zero-argument "
            "question answers it with a constant, so the answer restates which "
            "member the object is."
        ),
        witness_capabilities=(CapabilityTag.CLOSED_FAMILY_DISPATCH,),
    )
    OWN_STATE_BRANCH_ANSWER = _pattern(
        stable_id=41,
        display_name="Own-State Branch Answer",
        required_relation=(
            "A frozen record derives a bool from its own state and callers "
            "branch on it, so each branch restates a state of the record that "
            "its type does not declare as a subtype."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    LAMBDA_FOLD = _pattern(
        stable_id=42,
        display_name="Lambda Fold",
        required_relation=(
            "Each override of a method calls exactly one of the callables it "
            "receives and callers pass lambdas, so the family is selected by "
            "call-site branches instead of named overrides."
        ),
        witness_capabilities=(CapabilityTag.CLOSED_FAMILY_DISPATCH,),
    )
    ZERO_ONE_TUPLE = _pattern(
        stable_id=43,
        display_name="Zero-Or-One Tuple",
        required_relation=(
            "Every return of one function is an empty or a one-element tuple, "
            "with both, so presence and absence are spelled as a collection "
            "that callers branch on by iterating."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    THREADED_ABSENCE = _pattern(
        stable_id=44,
        display_name="Threaded Absence",
        required_relation=(
            "A parameter declared `X | None` without a default is compared with "
            "None in its own body, so absence the caller decided is passed down "
            "and asked again."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    IDENTICAL_ARMS = _pattern(
        stable_id=45,
        display_name="Identical Arms",
        required_relation=(
            "Every arm of one branch runs the same code, so its tests "
            "distinguish cases that the code then treats identically."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    UNDISTINGUISHED_TYPE_TEST = _pattern(
        stable_id=46,
        display_name="Undistinguished Type Test",
        required_relation=(
            "Rungs of one isinstance ladder run the same code, adjacent to each "
            "other or as the else does, so those classes are told apart only "
            "to be treated identically."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    NAME_ONLY_SUBCLASS = _pattern(
        stable_id=47,
        display_name="Name-Only Subclass",
        required_relation=(
            "A subclass declares nothing and every spelling of it constructs or "
            "raises it, so it differs from its base only by name."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY,),
    )
    UNDISTINGUISHED_ENUM_MEMBERS = _pattern(
        stable_id=48,
        display_name="Undistinguished Enum Members",
        required_relation=(
            "Members of one plain Enum are only ever named together, so no code "
            "treats one differently from the other."
        ),
        witness_capabilities=(CapabilityTag.ENUMERATION,),
    )

    OWN_TYPE_TEST = _pattern(
        stable_id=49,
        display_name="Own-Class Type Test",
        required_relation=(
            "A consumer tests a value against a class the scan declares, so it "
            "re-derives at the call site what a method of that class would answer."
        ),
        witness_capabilities=(CapabilityTag.CLOSED_FAMILY_DISPATCH,),
    )
    FLAT_MODULE_WITH_DECLARED_PACKAGE = _pattern(
        stable_id=50,
        display_name="Flat Module With A Declared Package",
        required_relation=(
            "A destination table declares the package a module's behaviour "
            "belongs to, and the module still sits flat beside that package."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    RESTATED_BASE = _pattern(
        stable_id=51,
        display_name="Restated Base",
        required_relation=(
            "A class lists a base that another of its bases already has in its "
            "C3 order, and the class's order is the same without it, so the "
            "base list restates an ancestry its other bases declare."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING,),
    )
    RESTATED_OVERRIDE = _pattern(
        stable_id=52,
        display_name="Restated Override",
        required_relation=(
            "A class declares a member exactly as the next class in its C3 "
            "order that declares it, so lookup without it reaches the same "
            "declaration bound to the same names: a second copy of one answer."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING,),
    )
    STRING_KEYED_FAMILY = _pattern(
        stable_id=53,
        display_name="String-Keyed Family",
        required_relation=(
            "Several functions select behaviour by comparing one key with "
            "overlapping string literals, so the strings are a nominal family "
            "kept by hand: its members are the literal groups no site tells "
            "apart, as many as the confusability graph's chromatic number."
        ),
        witness_capabilities=(CapabilityTag.CLOSED_FAMILY_DISPATCH,),
    )
    HIDDEN_IMPORT = _pattern(
        stable_id=54,
        display_name="Hidden Import",
        required_relation=(
            "A module imports a scanned module under `TYPE_CHECKING` or inside a "
            "function, and the import closes no load-time cycle, so hiding it "
            "keeps a second, invisible edge beside the import graph."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    HIDDEN_IMPORT_CYCLE = _pattern(
        stable_id=55,
        display_name="Hidden Import Cycle",
        required_relation=(
            "Modules import a hub's declarations under `TYPE_CHECKING` or inside "
            "functions because the hub already loads them: the declarations sit "
            "above their readers in the load order."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    LAYERING_VIOLATION = _pattern(
        stable_id=56,
        display_name="Layering Violation",
        required_relation=(
            "A declared composition root builds each service from the services it "
            "hands it, and code one service loads reads a declaration only a "
            "service built on it loads: the declaration sits above its readers' layer."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    ABSENT_ATTRIBUTE_PROBE = _pattern(
        stable_id=57,
        display_name="Attribute Probe That Never Succeeds",
        required_relation=(
            "A getattr or hasattr names, by a string literal, an attribute that no "
            "class the receiver is declared as, nor any subclass of those, binds or "
            "stores, so the probe's answer is fixed and the branch it guards is dead."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    SIBLING_OVERRIDE = _pattern(
        stable_id=58,
        display_name="Sibling Override",
        required_relation=(
            "Two or more classes override one inherited member with the same "
            "declaration, bound to the same names, and none inherits it from "
            "another of them: one answer to the ancestor's question written "
            "once per class instead of once on a class they share."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING,),
    )
    SIBLING_OVERRIDE_STEP = _pattern(
        stable_id=59,
        display_name="Sibling Override Step",
        required_relation=(
            "Two or more classes override one inherited method with different "
            "declarations, none inheriting it from another of them, and a call "
            "through the receiver is made by every one of them, or by every one "
            "but a class that reads the same member: a step of the ancestor's "
            "sequence written once per class, or left out of one, instead of once "
            "in the ancestor's method with the difference left to a hook."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING,),
    )
    EMBEDDED_CODE_LITERAL = _pattern(
        stable_id=60,
        display_name="Embedded Code Literal",
        required_relation=(
            "A non-docstring multiline string literal embeds substantial foreign "
            "source code (HTML/CSS/JS, JavaScript, shell, or SQL DDL) inside a "
            "Python module instead of a checked source asset owned on disk."
        ),
        witness_capabilities=(CapabilityTag.PROVENANCE,),
    )
    SILENT_MISSING_PATH_FALLBACK = _pattern(
        stable_id=61,
        display_name="Silent Missing Path Fallback",
        required_relation=(
            "A positive path-existence guard (`.is_file()`, `.exists()`, `.is_dir()`) "
            "silently drops missing entries from a declared collection or substitutes "
            "an empty container or default fallback object instead of failing loud."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    SILENT_EXCEPTION_FALLBACK = _pattern(
        stable_id=62,
        display_name="Silent Exception Fallback",
        required_relation=(
            "An exception handler catches `AttributeError` (EAFP `BOUND-7` bypass) "
            "or broad `Exception`/`BaseException`/bare `except` and silently swallows "
            "the failure into a constant, empty container, `None`, `pass`, or `continue`."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    CLONED_DECLARED_FAMILY = _pattern(
        stable_id=63,
        display_name="Cloned Declared Family",
        required_relation=(
            "Two unrelated modules declare distinct `DeclaredFamily` roots with the "
            "same name, splitting one closed family's members and metadata across "
            "drifting parallel registries."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
        ),
    )
    DOTTED_CLASS_ROSTER = _pattern(
        stable_id=64,
        display_name="Dotted Class Roster",
        required_relation=(
            "A literal collection of dotted class-path strings (`pkg.mod.ClassName`) "
            "restates capability membership of classes already declared in the "
            "repository instead of a nominal capability mixin or family base (MEMB-2)."
        ),
        witness_capabilities=(
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
        ),
    )
    OWNED_SINGLEDISPATCH = _pattern(
        stable_id=65,
        display_name="Owned Single-Dispatch",
        required_relation=(
            "A `@functools.singledispatch` or `@singledispatchmethod` dispatcher "
            "registers classes declared in this repository instead of placing the "
            "default method on the family base and overrides on the subclasses (IMPL-3 / IMPL-4)."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_DISPATCH,
            CapabilityTag.MRO_ORDERING,
        ),
    )
    TEST_FAKE_STAND_IN = _pattern(
        stable_id=66,
        display_name="Test Fake Standing In for Production Object",
        required_relation=(
            "A SimpleNamespace, MagicMock, or test-local class is used where "
            "the code expects a production type: passed to production code, as self "
            "for a production method, or stored on a production object. The test "
            "cannot reach states the production object would (Corollary 4.10)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
        ),
    )
    PREFIXED_CAPABILITY_CLASS = _pattern(
        stable_id=67,
        display_name="Prefixed Capability Class",
        required_relation=(
            "A general capability class glues a concrete consumer or family-member "
            "prefix onto its name (`<Prefix><Core>`) while declaring zero prefix-specific "
            "dependencies and serving classes outside that prefix across multiple "
            "hierarchies, or sibling `<PrefixA><Core>`/`<PrefixB><Core>` classes repeat "
            "the same members without deriving from one unprefixed `<Core>` base (Theorem 4.8)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    REPEATED_LEAF_MIXIN = _pattern(
        stable_id=68,
        display_name="Repeated Leaf Mixin",
        required_relation=(
            "Multiple subclasses of a shared base manually repeat the same non-conflicting "
            "capability mixin in their base lists instead of inheriting it once on the "
            "owning base (Proposition 4.2, Theorem 4.14)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    TYPE_ERASED_PARAMETER = _pattern(
        stable_id=69,
        display_name="Type-Erased Parameter Narrowed by Assertion",
        required_relation=(
            "A parameter typed as `object` or `Any` that is immediately narrowed by "
            "`assert isinstance(param, OwnClass)` restates the parameter's nominal type "
            "at runtime instead of declaring it on the signature (BOUND-1)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    MANUAL_WIRE_CODEC = _pattern(
        stable_id=70,
        display_name="Manual Dataclass Wire Codec",
        required_relation=(
            "A dataclass hand-rolling `to_wire` (`fields(self)` + `isinstance` chains), "
            "`_coerce_wire_field` field-name switches, or `from_payload`/`from_wire` "
            "dict unpacking restates the field schema that `WireRecord`/`FieldCodec` "
            "derives automatically (BOUND-2 / IMPL-1 / IMPL-3 / MEMB-5)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    SUBCLASS_LOOKUP_FAMILY = _pattern(
        stable_id=71,
        display_name="Hand-Rolled __subclasses__() Family Lookup",
        required_relation=(
            "A base class that scans `cls.__subclasses__()` by a class attribute key "
            "reinvents `DeclaredFamily.member_named` by hand, missing transitive "
            "subclasses and uniqueness checks (MEMB-1 / MEMB-4)."
        ),
        witness_capabilities=(
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
        ),
    )
    OMITTED_OPTIONAL_CAPABILITY_ARG = _pattern(
        stable_id=72,
        display_name="Omitted Optional Capability Keyword Argument",
        required_relation=(
            "A call to a class capability helper omits an optional keyword-only "
            "argument defaulting to `None` even though the caller already holds that "
            "exact binding in local scope or on `self` (IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    SEVERED_COOPERATIVE_SUPER = _pattern(
        stable_id=73,
        display_name="Severed Cooperative Mixin super() Chain",
        required_relation=(
            "A subclass inherits a cooperative capability mixin whose method chains "
            "through `super()` and overrides that method without calling `super()` "
            "(directly or through a helper) or delegating to the mixin, silently "
            "dropping the mixin from C3 MRO (IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.PROVENANCE,
        ),
    )
    SIBLING_OVERRIDE_BLOCK = _pattern(
        stable_id=74,
        display_name="Repeated Chained Block Across Sibling Overrides",
        required_relation=(
            "Two or more independent subclasses overriding the same inherited method "
            "repeat an identical chained multi-statement computation producing one local "
            "output from method parameters, restating a shared capability helper (IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.PROVENANCE,
        ),
    )
    OWNER_DEFAULT_LITERAL_OVERRIDE = _pattern(
        stable_id=75,
        display_name="Bare Literal Call-Site Override of Owner Default Constant",
        required_relation=(
            "A call to a class constructor passes a bare scalar literal for a keyword "
            "parameter whose default is owned by an `ALL_CAPS` class constant on that "
            "class, either duplicating the default or silently overriding the owner's "
            "invariant at a consumer call site (TIME-7 / MEMB-3)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    BASE_METHOD_SHADOWS_SIBLING_MIXIN = _pattern(
        stable_id=76,
        display_name="Base Method Shadows Sibling Mixin in C3 MRO",
        required_relation=(
            "In a multiple-inheritance class, an ancestor base's concrete no-op hook "
            "appears earlier in C3 MRO than a sibling mixin's concrete implementation "
            "without inheriting from the mixin or calling `super()`, silently turning "
            "the sibling mixin's override into dead code (Paper1 §4.1 / IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.PROVENANCE,
        ),
    )
    ERASED_DECODE_RECORD = _pattern(
        stable_id=77,
        display_name="Erased Decode Record Restating One Read Site",
        required_relation=(
            "A module-private dataclass whose every field is typed `object`/`Any` is "
            "built at exactly one call site from reads of one mapping: it restates "
            "that site's key set one-for-one and adds no type, so the mapping's shape "
            "is still unowned while the raw-read detectors no longer see it (BOUND-1 / "
            "BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    COINCIDENT_SPELLING = _pattern(
        stable_id=78,
        display_name="Declared-Name Test Across Unrelated Families",
        required_relation=(
            "One value is compared with the declared names of members of two or more "
            "families that share no abstract ancestor: the spellings coincide but the "
            "identities do not, so the consumer is coupled to a family that does not "
            "own the value (BOUND-8)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.PROVENANCE,
        ),
    )
    PARTIAL_POLICY_BYPASS = _pattern(
        stable_id=79,
        display_name="Partial Owner-Policy Bypass via External Base Escape Hatch",
        required_relation=(
            "Consumers reach through an external base class's raw-state method on an "
            "owned class family while bypassing a polymorphic policy method declared "
            "on that family that peer consumers call alongside it (IMPL-12 / BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    REPEATED_CONSUMER_DICT_ASSEMBLY = _pattern(
        stable_id=80,
        display_name="Repeated Consumer Raw-Extraction and Dict-Assembly Boilerplate",
        required_relation=(
            "Three or more consumer functions across multiple modules outside an owned "
            "class family extract values through the same zero-argument method on that "
            "family and hand-assemble dictionaries with the same multi-key literal schema "
            "instead of calling one entrypoint on the owning family (IMPL-12 / BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    CHURCH_ENCODED_DISPATCH = _pattern(
        stable_id=81,
        display_name="Church-Encoded Branch Selector or One-Arm Callback Hook",
        required_relation=(
            "A class family's overrides only select or invoke caller-supplied branch "
            "parameters or no-op without reading receiver state, encoding `isinstance` "
            "dispatch as a Church boolean (`select_*(a, b)`) or subtype-named hook "
            "(`when_<Subclass>(action)`) while keeping the branch bodies at the caller "
            "(Paper1 Theorem 4.6 / IMPL-3)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.AUTHORITATIVE_DISPATCH,
        ),
    )
    OPTIONAL_FIELD_TRAMPOLINE = _pattern(
        stable_id=82,
        display_name="Flat Optional-Field Callback Trampoline",
        required_relation=(
            "A method on a class with flat `T | None` attributes tests `self.<attr> is "
            "[not] None` solely to forward the attribute to a caller-supplied callback "
            "parameter instead of splitting the class into nominal state subtypes "
            "(Paper1 Theorem 4.6 / IMPL-9 / IDEN-3)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )
    NUMBERED_SIBLING = _pattern(
        stable_id=83,
        display_name="Numbered Sibling Of An Existing Definition",
        required_relation=(
            "A definition is named as an existing definition plus a counter "
            "(`Stem2`, `stem_3`) and is not a member of the family that stem names: "
            "the name was taken, so a second declaration was numbered beside the "
            "first instead of joining its owner (BOUND-1 / IDEN-3)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    SINGLE_SITE_FAMILY = _pattern(
        stable_id=84,
        display_name="Class Family Built And Asked At One Site",
        required_relation=(
            "A class family confined to one module has every member constructed in "
            "one function and each shared method asked at one site: the branch that "
            "function decides is restated as a family no second site shares, so the "
            "decision stays where it was under more declarations "
            "(Paper1 Theorem 4.6 / BOUND-1)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.PROVENANCE,
        ),
    )
    ATTRIBUTE_ALIAS_METHOD = _pattern(
        stable_id=85,
        display_name="Method That Renames One Of Its Receiver's Attributes",
        required_relation=(
            "A method's whole body returns one public attribute of its own receiver "
            "under another public name, and either several classes spell that same "
            "body or no class declares the method any other way: one answer is "
            "written once per class, or two names answer one fact and a consumer "
            "reading the second restates the first where no detector sees its "
            "spelling (BOUND-8 / IDEN-3)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    MANUAL_PRODUCT_ENUMERATION = _pattern(
        stable_id=86,
        display_name="Manually Enumerated Crossing Capability Product",
        required_relation=(
            "Three or more classes in a connected component manually re-declare crossing "
            "capability bundles (positive single-parent ancestry gap d_down > 0) instead "
            "of declaring each orthogonal capability mixin once at the owner and letting "
            "multiple inheritance derive the product automatically "
            "(Paper1 Proposition 4.2, Theorem 4.5, Corollary 4.12)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.MRO_ORDERING,
        ),
    )
    ITERATED_ABSENCE_WRAPPER = _pattern(
        stable_id=87,
        display_name="Absence Probe Disguised as Zero-or-One Iteration",
        required_relation=(
            "A `for` loop or comprehension iterates over a zero-or-one iterable wrapper "
            "or `is None` factory (e.g., `for x in OptionalPresence.from_optional(v):`) "
            "whose class family yields zero items when absent and one item when present "
            "without owning domain methods, restating an `if v is not None:` branch as "
            "iteration (Paper1 Theorem 4.6, Corollary 4.10; IMPL-9 / IDEN-3)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )
    PARTIAL_SIBLING_CAPABILITY_INHERITANCE = _pattern(
        stable_id=88,
        display_name="Under-Hoisted Partial Sibling Capability Inheritance",
        required_relation=(
            "A common base has three or more concrete leaf subclasses where a strict "
            "majority manually attach the same behavior-bearing capability mixin across "
            "two or more independent multiple-inheritance declarations while sibling "
            "leaves omit it, turning capability compliance into a multi-location leaf "
            "memory test (edit locations > 1) instead of hoisting the capability onto "
            "the shared base or a declared intermediate (Paper1 Theorem 4.6, Theorem 4.14, "
            "Corollary 6.2; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    SUBCLASS_IMPORT_SUITCASE = _pattern(
        stable_id=89,
        display_name="Hand-Maintained Subclass Registration Import Suitcase",
        required_relation=(
            "A discarded tuple, list, or set assignment (`_ = (SubA, SubB, ...)`) pins "
            "references to multiple subclasses of a common family root solely to keep "
            "imports alive for `__subclasses__()` or `DeclaredFamily` registration, "
            "forcing every new subclass to edit two locations (edit locations >= 2) and "
            "silently dropping omitted subclasses (Paper1 Theorem 4.6, Corollary 6.2; MEMB-1)."
        ),
        witness_capabilities=(
            CapabilityTag.CLASS_LEVEL_REGISTRATION,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )
    FORMAT_THEN_PARSE = _pattern(
        stable_id=90,
        display_name="Structured Value Flattened to String Then Parsed Back",
        required_relation=(
            "In-memory values are formatted into a string (f-string, `str.join`, `str.format`, "
            "`%`, or string concatenation) solely to pass straight into a same-repository class's "
            "`.parse(...)` / `.from_str(...)` / `.from_string(...)` decoder instead of calling a "
            "structured constructor or parametric factory on that type (Paper1 §2; BOUND-4)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    ZERO_CALLER_CAPABILITY_METHOD = _pattern(
        stable_id=91,
        display_name="Zero-Caller Suitcase Capability Method Introduced in Diff",
        required_relation=(
            "A newly declared public method on a capability/policy/mixin class has zero external "
            "callers across the repository, leaving an unused suitcase alongside existing free "
            "functions or unmigrated consumers (Paper1 Theorem 4.6, Corollary 4.10; IMPL-12 / TIME-6)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    DUPLICATE_DOMAIN_TYPE_FACTORY = _pattern(
        stable_id=92,
        display_name="Duplicate Consumer Factory for Owned Domain Type",
        required_relation=(
            "A newly declared consumer function or method constructs and returns an owned domain "
            "dataclass or `DeclaredFamily` type that already declares parametric/structured "
            "`@classmethod` factories, duplicating construction outside the type's own authority "
            "(Paper1 Theorem 4.6, Theorem 4.7; IMPL-12 / TIME-7)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )
    DISPATCH_TRAMPOLINE_METHOD = _pattern(
        stable_id=93,
        display_name="Dispatch Trampoline Method Carrying Caller Scope",
        required_relation=(
            "A dispatch hook (`handle_handle_*`, `handle_*`, `when_has_*`, `when_applicable`, "
            "`for_row_*`) either carries a double-prefixed codemod name or shovels six or more "
            "caller locals, class objects, or private helper functions across the method boundary "
            "to silence a branch detector without owning cohesive behavior (Paper1 Theorem 4.6; "
            "IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    INLINE_WIRE_HAND_MAP = _pattern(
        stable_id=94,
        display_name="Inline Raw-Mapping Hand-Map Bypassing Boundary Decoder",
        required_relation=(
            "A non-decoder function constructs a local wire record from raw mapping `.get(...)` "
            "or `['key']` reads (or `_MISSING_KEY` / `_require_mapping_key` sentinels) solely to "
            "unpack its attributes locally, evading raw-shape detection without decoding at the "
            "boundary via `.from_wire` or `FieldCodec.decode` (Paper1 §2; BOUND-1 / BOUND-2 / MEMB-5)."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_MAPPING,
            CapabilityTag.PROVENANCE,
        ),
    )
    SINGLE_FIELD_MARKER_MIXIN = _pattern(
        stable_id=95,
        display_name="Single-Field Methodless Mixin Proliferation",
        required_relation=(
            "A standalone `*Mixin` class with zero non-neutral bases and zero methods declares "
            "only a single instance field, shredding cohesive record schemas into one-field bags "
            "instead of sharing a domain record base or declaring the field on its owner "
            "(Paper1 Theorem 4.6; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    UNREAD_CAPABILITY_MARKER = _pattern(
        stable_id=96,
        display_name="Capability Marker Nothing Asks About",
        required_relation=(
            "A member-less class is a pure name, and a name is a fact when something "
            "asks for it. A member-less class that other classes inherit and that the "
            "scan reads nowhere but base lists changes no lookup and answers no "
            "question: the capability it declares is implemented by code it does not "
            "own, so a class missing that code is indistinguishable from one that has "
            "it (IDEN-3 / BOUND-8)."
        ),
        witness_capabilities=(
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    BORROWED_CONTEXT_MANAGER_ENTRY = _pattern(
        stable_id=97,
        display_name="Borrowed Context-Manager Entry on Caller-Owned Parameter",
        required_relation=(
            "Entering `with param:` or `async with param:` on a parameter a function "
            "did not construct invokes `param.__exit__` on return and silently closes "
            "or tears down the caller's open handle; lifecycle ownership belongs to "
            "the constructing scope or an explicit sub-context factory (Paper1 §2; IDEN-1)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    IMPORT_ONLY_FOR_MODULE_NAME = _pattern(
        stable_id=98,
        display_name="Non-Stdlib Module Imported Solely to Read `__name__`",
        required_relation=(
            "Importing a non-stdlib module at runtime solely to evaluate `mod.__name__` "
            "(for example, to spell a `python -m <mod>` subprocess argument) executes "
            "the module and pulls its entire transitive dependency graph into import "
            "time just to obtain a dotted module path string (Paper1 §2; BOUND-8)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    DEAD_PRIVATE_FUNCTION = _pattern(
        stable_id=99,
        display_name="Unreferenced Private Top-Level Function",
        required_relation=(
            "An undecorated top-level private function (`def _*`) with zero AST name, "
            "attribute, import, or string-literal references anywhere in the scanned "
            "repository is dead code carried across refactors (TIME-6)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    VOLATILE_CACHE_FINGERPRINT = _pattern(
        stable_id=100,
        display_name="Filesystem Mtime Hashed into Cache Key",
        required_relation=(
            "A cache fingerprint hashing `st_mtime`/`st_mtime_ns` answers when a file was "
            "written, not what it holds: a copy or restore busts the cache while the content "
            "stays, and `cp -p` or a checkout within one clock tick keeps the key while the "
            "content changes, serving stale entries (IDEN-7). A content digest answers the "
            "question; a digest of the producing source is that derivation, not a defect "
            "(pattern 132)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    AMBIENT_GLOBAL_RNG_MUTATION = _pattern(
        stable_id=101,
        display_name="Ambient Process-Global RNG Mutation in Library or Stage Code",
        required_relation=(
            "Calling `torch.manual_seed`, `torch.cuda.manual_seed*`, `random.seed`, or "
            "`np.random.seed` inside library or stage code mutates shared global RNG state "
            "across unrelated owners so upstream cache hits/misses shift downstream weights "
            "and invalidate content-addressed caches (IDEN-5)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    HOT_LOOP_DEVICE_SYNC = _pattern(
        stable_id=102,
        display_name="Unguarded Host-Device Sync Inside Training or Step Loop",
        required_relation=(
            "Calling `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `cuda.synchronize()`, "
            "or discarding a synchronous method when a `*_tensor`/`*_deferred` sibling "
            "exists stalls the accelerator every step instead of accumulating tensors on "
            "device and flushing on cadence (IMPL-13)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    EMPTY_LITERAL_TARGET_CALL = _pattern(
        stable_id=103,
        display_name="Empty Literal Target Collection Passed to Policy Context",
        required_relation=(
            "Passing an empty literal `()` or `[]` as the target collection to a scanned "
            "context-manager method where sibling call sites pass real targets silently "
            "turns the policy scope into a no-op (IMPL-10)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    NON_EXCEPTION_EXCEPT_HANDLER = _pattern(
        stable_id=104,
        display_name="Except Handler Catches Non-BaseException Class",
        required_relation=(
            "An `except` handler naming a scanned class that does not inherit "
            "`BaseException` is a latent `TypeError` bomb that crashes the first time "
            "the guarded block raises (BOUND-7 / IMPL-10)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    UNDER_HOISTED_CAPABILITY = _pattern(
        stable_id=105,
        display_name="Capability Inherited by Some Siblings and Hand-Wired by Peers",
        required_relation=(
            "When concrete subclasses of one family inherit a capability class while "
            "peer subclasses of the same family reference or wire that capability by hand "
            "instead of inheriting it in the MRO, the lattice is split and hand-wired "
            "peers drift out of sync (Paper1 Thm 4.3, Thm 4.6; MEMB-2)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    SECONDARY_CACHE_EVICTION = _pattern(
        stable_id=106,
        display_name="Cache Deletion or Eviction Outside the Repo Eviction Owner",
        required_relation=(
            "A concrete cache class performs filesystem or SQL deletion (`shutil.rmtree`, "
            "`.unlink`, `os.remove`, `DELETE FROM`) outside the repository's shared cache "
            "eviction base or entry-handle `remove()` override, duplicating eviction or "
            "silently wiping valid cached artifacts across reruns (Paper1 Thm 4.7; IDEN-5 / IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    ORPHAN_DISK_CACHE = _pattern(
        stable_id=107,
        display_name="Orphan Disk Cache Bypassing Repo Disk-Cache ABC Root",
        required_relation=(
            "When a repository declares a shared disk-cache ABC root with multiple concrete "
            "subclasses, a concrete `*Cache`/`*CachePolicy`/`*CacheStore` class performing "
            "disk persistence without inheriting that root splits cache versioning, atomic "
            "writes, and eviction policies across parallel owners (Paper1 Thm 4.6; IMPL-4 / MEMB-1)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    CACHE_KEY_INPUT_DRIFT = _pattern(
        stable_id=108,
        display_name="Uncertified Bespoke Cache Fingerprint or Key/Build Parameter Drift",
        required_relation=(
            "A disk-cache class either accepts build/load inputs absent from its key method "
            "or hand-maintains a multi-parameter `fingerprint`/`_compute_digest` signature "
            "instead of deriving the key on the base from one frozen `Inputs` record, leaving "
            "cache-key preservation uncertified so new build parameters silently serve stale "
            "artifacts (Paper4 Thm 2.6, Thm 6.5; IDEN-5)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    CPU_STAGED_PRETRAINED_LOAD = _pattern(
        stable_id=109,
        display_name="Pretrained Model Staged on CPU Before `.to(device)`",
        required_relation=(
            "Calling `AutoModel*.from_pretrained(...).to(device)` without `device_map=` or "
            "`low_cpu_mem_usage=True` materializes multi-GB weights on host CPU before moving "
            "them to the accelerator instead of loading directly onto the target device "
            "(IMPL-13 / BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    STATE_DICT_CPU_HASH = _pattern(
        stable_id=110,
        display_name="Raw Tensor-Byte Hashing Over `model.state_dict()` Loop",
        required_relation=(
            "Iterating `model.state_dict()` to feed raw weight tensors into a cryptographic "
            "hasher pulls multi-GB parameters from accelerator to CPU on every run instead "
            "of indexing immutable weight files by digest or using an on-device summary "
            "(IMPL-13 / BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.PROVENANCE,
        ),
    )

    SIBLING_METHOD_DUPLICATION = _pattern(
        stable_id=111,
        display_name="Sibling Subclasses Independently Repeat Unhooked Method",
        required_relation=(
            "Three or more concrete subclasses of a shared base each define the same "
            "non-dunder method name that neither the base nor any ancestor declares, "
            "restating a shared template or contract across every sibling leaf instead "
            "of lifting it onto the base class (Paper1 Thm 4.6, Thm 4.7; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    PARALLEL_UNROOTED_FAMILY = _pattern(
        stable_id=112,
        display_name="Parallel Unrooted Classes Repeating Role Suffix or Cache State",
        required_relation=(
            "Two or more concrete MRO-1 classes across separate modules share a domain "
            "role suffix with overlapping methods or a bounded-byte cache state shape "
            "without inheriting a shared base, duplicating lifecycle and policy across "
            "parallel standalone owners (Paper1 Thm 4.6; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    REPEATED_OOM_RETRY_LOOP = _pattern(
        stable_id=113,
        display_name="Repeated Hand-Rolled OOM Backoff / Retry Handler",
        required_relation=(
            "Multiple modules each hand-write `except` OOM backoff loops (`empty_cache`, "
            "halving batch/chunk size, or recursive split) instead of inheriting or "
            "calling one shared OOM-backoff batcher or stage capability (IMPL-12 / IMPL-13)."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    MANUAL_TENSOR_NBYTES = _pattern(
        stable_id=114,
        display_name="Manual `numel() * element_size()` Restating `Tensor.nbytes`",
        required_relation=(
            "Multiplying `<tensor>.numel() * <tensor>.element_size()` restates "
            "PyTorch's built-in `<tensor>.nbytes` property by hand (IMPL-12 / BOUND-2)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )

    KIND_KEYED_HANDLER_TABLE = _pattern(
        stable_id=115,
        display_name="Kind-Keyed Handler Dispatch Table Restating a Family",
        required_relation=(
            "A dict keyed by string literals or `*.declared_name` mapping kinds to "
            "handler functions and dispatched via `.get(...)` or subscript restates "
            "polymorphic family dispatch as a lookup table instead of methods owned "
            "by each declared family member (Paper1 Thm 4.6; IMPL-1 / IMPL-6 / MEMB-1)."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )

    DEAD_EXCEPT_FAMILY_LOOKUP = _pattern(
        stable_id=116,
        display_name="Dead `except KeyError` Around `DeclaredFamily.member_named`",
        required_relation=(
            "`DeclaredFamily.member_named(...)` raises `UnknownFamilyMember` "
            "(a `ValueError`), never `KeyError`; catching only `KeyError` around it "
            "leaves a dead fallback branch that crashes on real unknown inputs instead "
            "of calling `member_or_default(...)` or catching `UnknownFamilyMember` "
            "(BOUND-1 / FAIL-LOUD)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    DELETED_OWNER_KEPT_READER = _pattern(
        stable_id=117,
        display_name="Diff Deletes a Member a Typed Reader Still Reads",
        required_relation=(
            "A member name removed from a class in this diff must leave no reader whose "
            "receiver is typed as a class of that family (its MRO and its subclasses) "
            "while no class of the family still declares the name: the reader now raises "
            "`AttributeError` at run time. The declaration and every reader are one fact; "
            "deleting one copy needs the other gone in the same change (Paper1 Thm 4.7; "
            "TIME-1 / FAIL-LOUD)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    DATACLASS_FIELD_SHADOWED_BY_DESCRIPTOR = _pattern(
        stable_id=119,
        display_name="Dataclass Field Hidden by an Inherited Property or Abstract Member",
        required_relation=(
            "A dataclass member that declares a field with no default must not inherit a "
            "property or abstract member of the same name: `@dataclass` deletes the field's "
            "class attribute, so the ancestor's descriptor is what the class carries, and "
            "construction fails on a setter-less property or the class stays abstract. The "
            "base declares the shared fact as what its members are, a field, or types its "
            "consumer by the receiver (FAIL-LOUD / IDEN-2)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    DUPLICATE_CLASS_DECLARATION = _pattern(
        stable_id=118,
        display_name="Class Name Declared Twice in One Body",
        required_relation=(
            "A module or class body binds each class name with one `class` statement; a "
            "second straight-line statement rebinds the name and leaves the first class "
            "unreachable, a copy whose edits are dead (Paper1 Thm 4.7; IDEN-2 / TIME-6)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    PARALLEL_FOREIGN_CONTRACT = _pattern(
        stable_id=120,
        display_name="Repo Class Re-Declares an Imported Package's Contract",
        required_relation=(
            "A class whose module imports from a package must not take the name of a class in "
            "that package and state its whole abstract contract without inheriting it: one "
            "contract then has two declarations, two codecs or registries grow beside them, and "
            "values cross between them by hand (Paper1 Thm 3.2, 4.7; IDEN-3 / TIME-8)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    FAMILY_MEMBER_FLATTENED_TO_BUILTIN = _pattern(
        stable_id=121,
        display_name="Family Members Merged by a Builtin Coercion of Their Value",
        required_relation=(
            "A consumer must not pass a family attribute whose members bind values of "
            "different kinds through `bool()`, `int()`, `str()`, `float()` or a truth test "
            "that maps two members to one result: the consumer then runs one path for members "
            "the family declares distinct. The member answers what the consumer needs as its "
            "own property or method (BOUND-8; Paper1 Thm 3.2)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    SIBLING_QUERIES_DISAGREE_IN_ONE_FUNCTION = _pattern(
        stable_id=122,
        display_name="One Function Reads a Query and Its Filtered Sibling",
        required_relation=(
            "A function must not take one answer from a query and another answer to the same "
            "question from that query's filtered sibling: the two results disagree on every "
            "member the filter drops, and the function combines them as if they agreed. One "
            "question has one query the function reads once (IDEN-5 / IMPL-12; Paper1 Thm 4.7)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )

    ORPHANED_NOOP_HOOK = _pattern(
        stable_id=123,
        display_name="Call Into a No-Op Hook Nothing Overrides",
        required_relation=(
            "A method called through its own class must not be a no-op (a docstring, `del`, "
            "`pass` or an empty `return`) that no class in the program defines again: every call "
            "then gets the empty answer, and whatever the call site computed before is silently "
            "gone. The call reaches the implementation, or the hook is abstract so every member "
            "supplies it (FAIL-LOUD; Paper1 Cor 4.10)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    NEW_READ_OF_UNDECLARED_MEMBER = _pattern(
        stable_id=124,
        display_name="Diff Leaves a Read or Keyword Its Callee Never Declares",
        required_relation=(
            "A read this diff writes, `x.name` or `Cls.name`, whose receiver resolves to a class "
            "of the repository must name a member some class of that family (its MRO and its "
            "subclasses) declares: a method, field, slot, nested class or `self.name =` "
            "assignment, and a keyword a call passes must name a parameter of some function the "
            "call can reach. A call left on a renamed or split member or parameter, or written "
            "against one that never existed, raises `AttributeError` or `TypeError` when it runs, "
            "and no test that skips it can tell (Paper1 Thm 4.7, Cor 4.10; FAIL-LOUD)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
    )
    CONSTRUCTION_SITE_SKIPS_SETUP_CALL = _pattern(
        stable_id=125,
        display_name="Construction Site Skips the Setup Call Its Siblings Make",
        required_relation=(
            "When construction sites of a class follow `x = Cls(...)` with one method call on "
            "the new object before any other use, that call is a step of constructing it: it "
            "belongs in `Cls.__init__`, taking its argument as a constructor parameter. A new "
            "construction site that skips the step builds an object the other sites never see "
            "(personal-model's `PlateauTracker`: 6 of 8 sites never seeded the starting score, "
            "so the first reading was promoted unconditionally). 'Remember to call X after "
            "building it' is a fact copied to every site (Paper1 Thm 4.6; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    UNRESOLVED_NAME_WRITTEN = _pattern(
        stable_id=126,
        display_name="Diff Writes a Name Nothing Binds",
        required_relation=(
            "Every name a changed function loads must be bound where Python looks it up: a local, "
            "parameter, enclosing function, module global, import or builtin (F821), and a name "
            "assigned anywhere in a function is local throughout it, so a read before that "
            "assignment cannot reach the module-level name it shadows (F823). Python resolves "
            "both only when the line runs, so the module imports cleanly and every test that "
            "skips the line passes; the first call raises `NameError` or `UnboundLocalError` "
            "(personal-model `_HeldOutUnit.group` calling `ChoiceMenu` without importing it; a "
            "local `row_source` shadowing the module function; Paper1 Cor 4.10; FAIL-LOUD)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    DECLARED_NAME_FLATTENED_TO_TEXT = _pattern(
        stable_id=127,
        display_name="Diff Writes a Declared Member's Identity Into Composite Text",
        required_relation=(
            "A class's own identity name (`cls.declared_name`) joined with other text in an "
            "f-string (`f\"cognitive_hf:{cls.declared_name}\"`) is a key every reader must split "
            "to recover the class it came from: the member is flattened to text inside the "
            "program that declared it. Carry the member, or a record holding it (BOUND-8; "
            "Paper1 Thm 3.2)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    LITERAL_KEYED_FAMILY = _pattern(
        stable_id=128,
        display_name="Family Spelled as Literal Dict Keys Across Modules",
        required_relation=(
            "Values of one constructor stored under literal string keys "
            "(`companions[\"val_kl_text\"] = HeldOutSample.of(...)`) in two or more modules form "
            "a family no class declares: each module spells its members, nothing lists them, and "
            "a misspelt key is a new member. Declare the family and let each member build its "
            "value (MEMB-4; Paper1 Thm 3.2)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    COMPARES_RETURNED_KEY = _pattern(
        stable_id=129,
        display_name="Comparison Against a Key Another Function Returns",
        required_relation=(
            "A string literal a function hands out as a key (`return ((\"primary\", self), ...)`, "
            "`return {\"primary\": ...}`) and tested with `==` or `!=` elsewhere "
            "(`if name != \"primary\"`) is the member's identity restated as text; renaming the "
            "key silently stops the test matching. Give the member a type and ask it (IDEN-3)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    REPEATED_PURE_MEASUREMENT = _pattern(
        stable_id=130,
        display_name="The Same Pure Measurement Taken Twice on an Unchanged Value",
        required_relation=(
            "A measurement (a forward pass of one argument over another, mutating neither) "
            "reached twice in one function with the same argument and nothing writing it "
            "between recomputes what the first call already answered: Stage 0b measured the "
            "held-out CE of unchanged weights three times before step 1. One memo at the "
            "measurement's owner, keyed on what changes its input, removes every repeat "
            "(Paper1 Thm 4.6)."
        ),
        witness_capabilities=(CapabilityTag.SHARED_ALGORITHM_AUTHORITY,),
    )
    NEW_TYPE_ERROR_WRITTEN = _pattern(
        stable_id=131,
        display_name="A Type Error the Diff Introduces",
        required_relation=(
            "A constructor that omits a field the diff made required, or a value of the wrong "
            "type passed where a declared type is required, imports cleanly and passes every "
            "test that never builds it. The whole-tree mypy build at head reports it and the "
            "base build does not (personal-model #3015: four runtime crashes and mislabels from "
            "one typing change) (Paper1 Cor 4.10)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    HAND_BUMPED_REVISION = _pattern(
        stable_id=132,
        display_name="A Revision Someone Must Remember to Bump",
        required_relation=(
            "A `*VERSION`/`*REVISION` constant assigned a literal beside the code it describes "
            "changes only when someone remembers to bump it; the code changes and every entry it "
            "keys is served stale (personal-model: 17 `FORMAT_VERSION` cache classes; NRA's "
            "`_QUERY_CACHE_SCHEMA_VERSION`). A digest of the producing code derives it "
            "(Paper1 Cor 4.10)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    LIBRARY_VERSION_IN_KEY = _pattern(
        stable_id=133,
        display_name="A Library Version Typed Into a Value",
        required_relation=(
            "`<library>.__version__` written into a key, record or call argument restates one "
            "entry of the lock file, which owns every installed version; the key misses every "
            "library nobody listed (Paper1 Thm 4.7)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    FORGOTTEN_CAPABILITY_MIXIN = _pattern(
        stable_id=134,
        display_name="A Family Member Forgot the Capability Mixin Its Siblings Inherit",
        required_relation=(
            "Three or more concrete members of a family inherit a capability mixin only that "
            "family uses, and they are at least two thirds of the members that have not refused "
            "it (answered its surface themselves or took an alternative to it), so each remaining "
            "member forgot it: inheriting the capability "
            "is a per-member memory test that a new member fails silently. The family base "
            "inheriting the mixin once gives it to every member, including future ones "
            "(Paper1 Thm 4.6, Thm 4.14, Cor 6.2; IMPL-12)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
    )
    LOCATION_SPELLED_TWICE = _pattern(
        stable_id=135,
        display_name="A Location Spelled at Several Sites",
        required_relation=(
            "Path expressions starting from the same argument-free call (`Path.home()`) whose "
            "leading string segments agree name one directory several times with no owner; moving "
            "it means finding every spelling (personal-model: `~/.cache/personal-model` built in "
            "three modules) (Paper1 Thm 4.7)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    ENVIRONMENT_FACT_SPELLED_TWICE = _pattern(
        stable_id=136,
        display_name="An Environment Key Spelled in Several Modules",
        required_relation=(
            "An environment variable some module sets and another module also sets or reads is "
            "one fact with several owners; a launcher that forgets the export runs without it "
            "(personal-model: `TORCHINDUCTOR_CACHE_DIR`, a 294 s recompile) (Paper1 Thm 4.7)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    ENVIRONMENT_READ_WITHOUT_WRITER = _pattern(
        stable_id=137,
        display_name="A Repository's Environment Key Read and Never Set",
        required_relation=(
            "A key named for the repository is set by nothing outside it; when nothing inside sets "
            "it either, every read takes the default and the override is dead (personal-model: "
            "`PERSONAL_MODEL_CPU_CACHE`)."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
    )
    SHADOW_DECLARED_FAMILY_SIDE_TABLE = _pattern(
        stable_id=138,
        display_name="Parallel DeclaredFamily Side-Table Re-Decoding an Existing Nominal Hierarchy",
        required_relation=(
            "A parallel `DeclaredFamily` side-table whose `member_named(...)` or "
            "`member_or_default(...)` lookup re-decodes string attributes off an already-nominal "
            "domain object hides behavior outside the existing higher-blast-radius parent "
            "hierarchy instead of lifting the capability as a mixin or method onto that parent."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
    )
    LOW_CARDINALITY_DECLARED_FAMILY = _pattern(
        stable_id=139,
        display_name="Low-Cardinality DeclaredFamily Disguising a Narrow Special-Case Branch",
        required_relation=(
            "A keyed/lookup `DeclaredFamily` with fewer than two genuine non-null concrete "
            "members (or 1-2 concrete leaves plus `NullMember` mirroring another `DeclaredFamily`'s "
            "keys) disguises a narrow `if` branch as a registry instead of folding the behavior "
            "into a capability mixin or default method on the parent class."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
    )
    INVERTED_NULL_POLICY_FAMILY = _pattern(
        stable_id=140,
        display_name="Inverted NullMember Silent Opt-Out on a Policy or Capability Family",
        required_relation=(
            "A policy, limit, or capability `DeclaredFamily` whose unknown-member fallback "
            "silently returns a `NullMember` no-op over an existing domain hierarchy lets new or "
            "unmentioned siblings silently bypass the invariant instead of enforcing a "
            "global-default plus explicit-exception polarity on the parent hierarchy."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
        ),
    )
    SINGLE_CONSUMER_MIXIN = _pattern(
        stable_id=141,
        display_name="Single-Consumer Mixin Horizontally Slices One Concrete Owner",
        required_relation=(
            "A mixin or horizontal-slice helper base with exactly one concrete subclass in the "
            "repository adds MRO depth without sharing behavior across a family. Fold it back "
            "into its sole owner via `nra codemod collapse-mixin` or extract a genuine composed "
            "collaborator field; never replace it with a 1-caller pass-through facade."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING, CapabilityTag.TYPE_LINEAGE),
    )
    MRO_DEPTH_CEILING = _pattern(
        stable_id=142,
        display_name="Concrete Class Exceeds Hard Repository MRO Depth Ceiling",
        required_relation=(
            "A concrete class inheriting more than 8 repository-declared bases has been "
            "horizontally sliced into stacked mixins. Collapse single-consumer mixins via "
            "`nra codemod collapse-mixin` or compose cohesive collaborators instead of adding "
            "inheritance layers."
        ),
        witness_capabilities=(CapabilityTag.MRO_ORDERING, CapabilityTag.TYPE_LINEAGE),
    )
    CEREMONY_BOUND_WRAPPER = _pattern(
        stable_id=143,
        display_name="Ceremony Bound* Wrapper Over Too Few Call Sites or Methods",
        required_relation=(
            "A frozen/slotted `(owner, arg)` wrapper instantiated at <= 2 call sites or wrapping "
            "<= 3 methods adds net-positive ceremony LOC without a genuine multi-caller cluster. "
            "Inline the wrapper back onto the owner or pass the argument directly."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
    )

    STRINGLY_TYPED_WIRE_READ = _pattern(
        stable_id=144,
        display_name="Stringly-Typed Wire or Dict Read Bypassing Nominal Record Schema",
        required_relation=(
            "Wire/JSON rows and schema dicts must be decoded once at the boundary into the "
            "declared nominal record class and read via typed attributes rather than raw "
            "string-key subscripting or `.get(...)`."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS),
    )
    DROPPED_CARRIER_FIELD = _pattern(
        stable_id=145,
        display_name="Intermediate Carrier Field Written But Never Read Downstream",
        required_relation=(
            "Every field written or accumulated on a read-back intermediate carrier class must "
            "be read and forwarded into its downstream consumer or deleted."
        ),
        witness_capabilities=(CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE),
    )
    BARE_PRIMITIVE_UNIT_SCOPE_CONFLATION = _pattern(
        stable_id=146,
        display_name="Bare-Primitive Comparison, Ratio, or Delta Mixing Distinct Units or Scopes",
        required_relation=(
            "Comparisons, ratios, and error deltas must not mix bare primitive operands carrying "
            "distinct physical unit suffixes or opposing measurement/split scope qualifiers; wrap "
            "distinct units and scopes in nominal types with explicit conversions."
        ),
        witness_capabilities=(CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.NOMINAL_IDENTITY),
    )
    BOOLEAN_CAPABILITY_PATCH = _pattern(
        stable_id=147,
        display_name="Base Hierarchy Boolean Opt-Out Flag Patched Onto Subtypes",
        required_relation=(
            "Base hierarchies must not add `ClassVar[bool]` or class-level boolean opt-out flags "
            "that subclasses flip and consumers branch on; push divergent behavior onto distinct "
            "nominal subtypes or capability protocols."
        ),
        witness_capabilities=(
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
        ),
    )
    SINGLE_OWNER_PASSTHROUGH_FACADE = _pattern(
        stable_id=148,
        display_name="Single-Owner Pass-Through Facade Substituting for a Mixin or Owner Method",
        required_relation=(
            "A delegating facade class holding an owner reference without independent state or "
            "multi-caller reuse must not be used to slice a class horizontally or dodge mixin/MRO "
            "rules; fold the methods into the owner or extract a cohesive collaborator with its "
            "own state and invariants."
        ),
        witness_capabilities=(CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
    )
    PRIVATE_ATTR_FREE_FUNCTION_DUMP = _pattern(
        stable_id=149,
        display_name="Free-Function Helper Dump Reaching Into a Repo Class's Private State",
        required_relation=(
            "Do not horizontally slice a class into top-level free functions that all take the "
            "same repo class as their first parameter and reach into its private `_` attributes; "
            "keep behavior on the owning class or a cohesive composed collaborator with an "
            "explicit interface."
        ),
        witness_capabilities=(CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY),
    )
    NOMINAL_REFLECTION_ESCAPE = _pattern(
        stable_id=150,
        display_name="Literal-Attribute Reflection Bypassing a Repo Nominal Type",
        required_relation=(
            "Do not use literal-string `getattr`, `hasattr`, or `setattr` on repo-owned nominal "
            "objects to bypass static typing or silently fall back on missing attributes; use "
            "direct typed attribute access, a `Protocol`, or explicit subtype dispatch."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE),
    )
    SILENT_EXCEPT_FALLBACK_SWALLOW = _pattern(
        stable_id=151,
        display_name="Silent `except` Handler Swallowing Failures Into a Trivial Fallback",
        required_relation=(
            "Do not swallow broad exceptions or nominal-decoder errors into silent `None` or "
            "empty-literal fallbacks without logging or re-raising; propagate the failure, "
            "return a typed error union, or handle only the narrow expected boundary error."
        ),
        witness_capabilities=(CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION),
    )
    BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT = _pattern(
        stable_id=152,
        is_micro_split=True,
        display_name="Non-Boolean `ClassVar` Opt-Out Tag or Silent No-Op Subclass Override",
        required_relation=(
            "Base hierarchies must not bypass subtype contracts via non-boolean `ClassVar` "
            "discriminant tags branched on by consumers or concrete subclass no-op method "
            "overrides (`pass` / `return None`); split the capability into distinct nominal "
            "subtypes or protocols."
        ),
        witness_capabilities=(
            CapabilityTag.CAPABILITY_MARKER_IDENTITY,
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
        ),
    )
    STRATUM_BOUNDARY_VIOLATION = _pattern(
        stable_id=153,
        display_name="Cross-Stratum or Forbidden Dependency Violation (Including TYPE_CHECKING)",
        required_relation=(
            "Every symbol must reside in a stratum at or above its dependencies' strata and "
            "free of that stratum's forbidden external roots; hiding an upward import behind "
            "`if TYPE_CHECKING:` or a local import does not fix the architectural inversion. "
            "Hoist lower-clean symbols, split mixed files, or introduce an ABC/hook at the "
            "minimum inversion seam via `nra boundary`."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.PROVENANCE,
        ),
    )
    TYPE_ANNOTATION_WIDENING_ESCAPE = _pattern(
        stable_id=154,
        display_name="Diff Widens Concrete Type Annotation to `object` or `Any` Escape Hatch",
        required_relation=(
            "Do not erase a concrete domain type annotation to `object` or `Any` to silence a "
            "layer or cycle error; move the owning type to its legal stratum or declare a narrow "
            "ABC/Protocol at the boundary seam (`nra boundary`)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.TYPE_LINEAGE,
        ),
    )
    UNCOMPRESSED_HIERARCHY_SPLIT = _pattern(
        stable_id=155,
        display_name="Uncompressed Additive Hierarchy Split (Negative MDL)",
        required_relation=(
            "Do not add a new intermediate base or mixin class solely to clear a 1-2 line "
            "no-op opt-out or minor override when net LOC and net AST nodes increase; "
            "compress the duplicated family or delete the unused hook instead."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    MISPLACED_CARRIER_FIELD = _pattern(
        stable_id=156,
        display_name="Lower-Layer Carrier Record Parks Fields Consumed Only in Upper Layer(s)",
        required_relation=(
            "Relocate upper-layer-only fields off the lower-layer carrier record into the "
            "upper-layer package/stratum that consumes them instead of bridging them through "
            "the lower layer."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )
    LITERAL_SENTINEL_COERCION = _pattern(
        stable_id=157,
        display_name="Method or Property Coerces Optional Field (`None`) to Hardcoded Domain Literal",
        required_relation=(
            "Do not collapse `None` on an optional attribute into a hardcoded domain literal "
            "(especially a string/int matching an enum member in another stratum); relocate the "
            "field to its owning layer or model the absent state nominally."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.PROVENANCE,
        ),
    )
    HORIZONTAL_SUBCLASS_EXPLOSION = _pattern(
        stable_id=158,
        display_name="Base Class Has Horizontal Explosion of Tiny Hollow Subclasses",
        required_relation=(
            "Do not mint 6+ tiny hollow subclasses (<= 1 method, <= 2 class attributes) on one base "
            "just to wrap another object or configure 1-2 fields; collapse them into a mixin, "
            "parameterized instance, or declarative registration on the authority."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    GENERALIZATION_TAX = _pattern(
        stable_id=159,
        display_name="Generalization Tax (Single-Consumer Abstraction Inflating Net LOC)",
        required_relation=(
            "Do not add a new Protocol, ABC/Generic base, or adapter wrapper with <=1 concrete "
            "consumer when abstraction_LOC + adapter_LOC > deleted_LOC; inline or wait until a "
            "second concrete consumer actually deletes duplicate code."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    MODE_BAG_PARAMETERS = _pattern(
        stable_id=160,
        display_name="Boolean Mode Switch Paired With Multiple Optional Branch-Selected Parameters",
        required_relation=(
            "Do not thread a `(bool, X | None, Y | None, ...)` mode bag through functions or "
            "methods, or inline `is not None` branch selection at the leaf to bypass "
            "`threaded_absence`; replace the parameter bag with a polymorphic policy/mode family."
        ),
        witness_capabilities=(
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    REPEATED_SIBLING_PREDICATE = _pattern(
        stable_id=161,
        display_name="Repeated Non-Trivial Boolean Predicate Across Sibling Methods on One Class",
        required_relation=(
            "Do not duplicate the same non-trivial boolean predicate (comprehension `all`/`any`, "
            "compound boolean expression, or compound comparison) across three or more sibling "
            "methods or staticmethods of one class; extract a single named predicate owner on "
            "the class or shared policy base."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    READER_WITHOUT_WRITER = _pattern(
        stable_id=162,
        display_name="Reader or Variant Branch Handles a Key/Tag With Zero Production Writers",
        required_relation=(
            "Do not keep compatibility reader keys or variant branches (`d.get(old_key)`, "
            "`if kind == old_tag`) on first-party records once zero production writers emit "
            "them across the repository and `--with` sibling repos; delete the dead migration "
            "branch and its test-only fixtures."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.CLOSED_FAMILY_DISPATCH,
        ),
    )

    FIRST_PARTY_DEFENSIVE_SHIM = _pattern(
        stable_id=163,
        display_name="First-Party Defensive Compatibility Shim (Import Fallback, Chained Lookup, Dead Union Type, or Re-Export Stub)",
        required_relation=(
            "Do not keep first-party compatibility glue (`try: from pkg.new ... except ImportError: "
            "from pkg.old ...`, chained `getattr`/`dict.get` key fallbacks, `isinstance(x, New | Old)` "
            "where `Old` has zero production producers, or pure re-export stub modules); migrate "
            "remaining callers and delete the shim."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    NEAR_DUPLICATE_TEMPLATE_BLOCK = _pattern(
        stable_id=164,
        display_name="Near-Duplicate Multi-Clause Template String or Sibling Method Body",
        required_relation=(
            "Do not copy multi-clause template strings (QSS/CSS/HTML/SQL/f-string stylesheets) "
            "or near-verbatim sibling method bodies across classes; hoist one parameterized "
            "template/hook onto the shared base or owning renderer and call it everywhere."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.TYPE_LINEAGE,
        ),
    )

    REDUNDANT_PROTOCOL = _pattern(
        stable_id=165,
        display_name="Dead or Single-Owner Protocol / Thin Contract Class",
        required_relation=(
            "Do not keep an unreferenced Protocol or a single-owner Protocol whose sole "
            "covering concrete/parent owner is already acyclically importable; rewrite type "
            "annotations directly to the real owner and delete the ceremony class or emptied "
            "thin contract module (`CollapseProtocolOperation`)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.TYPE_LINEAGE,
        ),
    )

    FIELD_SHADOWS_PARENT_METHOD = _pattern(
        stable_id=166,
        display_name="Subclass Field or Class Attribute Shadows Ancestor Method",
        required_relation=(
            "A subclass dataclass field, non-callable class attribute, or annotated `__init__` "
            "instance attribute must not share a name with a non-property method (instance, "
            "`@classmethod`, `@staticmethod`, concrete or `@abstractmethod`) declared on an "
            "ancestor in C3 MRO; shadowing replaces the callable with data and breaks method "
            "dispatch with `TypeError: ... is not callable` (IDEN-2 / Paper1 §4.1)."
        ),
        witness_capabilities=(
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.PROVENANCE,
        ),
    )

    SHADOW_ENUM_STRATEGY = _pattern(
        stable_id=167,
        display_name="Shadow-Enum Strategy Hierarchy Mirroring an Existing Enum",
        required_relation=(
            "Do not maintain a parallel AutoRegisterMeta, KeyedAutoRegistry, or ABC "
            "strategy hierarchy whose concrete leaves map 1:1 onto an existing Enum via a "
            "class-attribute key; fold stateless behavior directly onto the Enum and delete "
            "the shadow hierarchy (`CollapseShadowEnumStrategyOperation`, IMPL-2 / Paper1 Theorem 4.8)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.ENUMERATION,
            CapabilityTag.TYPE_LINEAGE,
        ),
    )

    MAPPING_DATACLASS_CODEC_LANDMINE = _pattern(
        stable_id=168,
        display_name="Container-Inheriting Dataclass Intercepted by FieldCodec",
        required_relation=(
            "A `@dataclass` participating in `FieldCodec` / `TypedTable` / `LockedStore` "
            "serialization must not inherit a codec-intercepted container base (`Mapping`, "
            "`MutableMapping`, `dict`, `list`, `tuple`, `frozenset`) without declaring an "
            "explicit `WireValue`/`FieldRepresentation` wire form; otherwise `FieldCodec` "
            "dispatches to the container decoder and silently decodes the record back as a "
            "plain `dict`/`list`/`tuple` (IDEN-2 / BOUND-1)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.MRO_ORDERING,
        ),
    )

    NON_NOMINAL_RECORD_DECLARATION = _pattern(
        stable_id=169,
        display_name="Non-Nominal Structural Record Declaration (TypedDict / NamedTuple)",
        required_relation=(
            "Internal domain records should be declared as nominal `@dataclass` classes "
            "rather than structural `TypedDict`s (outside PEP 692 `Unpack` / `**kwargs` "
            "typing) or non-JIT `NamedTuple`s, so they carry runtime nominal identity and "
            "participate in multiple-inheritance MRO factoring (Paper1 §3 Thm 3.2 / IMPL-3)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.TYPE_LINEAGE,
        ),
    )

    FREE_FUNCTION_RECEIVER_CLUSTER = _pattern(
        stable_id=170,
        display_name="Same-Module Free-Function Cluster on Nominal Receiver Class",
        required_relation=(
            "Four or more top-level free functions in the same module taking the same "
            "module-declared nominal class as parameter 1 slice behaviour outside that "
            "class's MRO; move them onto the owning class as methods so subclasses can "
            "inherit and override them directly (Paper1 Thm 4.6)."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    STATELESS_NAMESPACE_CLASS = _pattern(
        stable_id=171,
        display_name="Stateless Namespace-Bag Class",
        required_relation=(
            "A top-level class with zero instance state, zero bases, and zero subclasses "
            "that only groups `@staticmethod`/`@classmethod` methods and constants supplies "
            "no inheritance edge; un-nest it into module-level functions and constants "
            "(`nra codemod collapse-namespace-class`, Paper1 Thm 4.6)."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    SINGLE_CALLER_WRAPPER = _pattern(
        stable_id=172,
        display_name="Single-Caller Wrapper Class",
        required_relation=(
            "A zero-base, zero-subclass class instantiated from a single caller scope "
            "(either an owner-bound delegate attribute or an ephemeral single-caller wrapper) "
            "boxes fields and methods without shared inheritance; fold it onto its sole owner "
            "or module functions (`nra codemod collapse-single-caller-wrapper`, Paper1 Thm 4.6)."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    DEAD_PRIVATE_METHOD = _pattern(
        stable_id=173,
        display_name="Unreferenced Private Method",
        required_relation=(
            "An undecorated or static/classmethod non-dunder private method (`def _*`) on a "
            "non-Protocol class whose name is never read, called, imported, or named in a "
            "string literal anywhere in the scanned repository is dead code carried across "
            "refactors; delete it with `nra codemod delete-member` (Paper1 §1, Paper4 Thm 2.6)."
        ),
        witness_capabilities=(
            CapabilityTag.PROVENANCE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    COMPOUND_WRAPPER_TOWER = _pattern(
        stable_id=174,
        display_name="Compound-Named Single-Inheritance Wrapper Tower",
        required_relation=(
            "A linear single-inheritance chain of two or more compound-named forwarding "
            "wrappers (`Base -> ABase -> BABase -> ...`) whose added name constituents match "
            "existing orthogonal providers creates classitis without lowering the outside-pair "
            "floor; collapse the intermediate wrappers into one flat multiple-inheritance "
            "class (`nra codemod collapse-wrapper-tower`, Paper1 Fig. 10, Thm 4.6, Prop 4.2)."
        ),
        witness_capabilities=(
            CapabilityTag.TYPE_LINEAGE,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    REPEATED_SEQUENCE_INDEX_IN_LOOP = _pattern(
        stable_id=175,
        display_name="Repeated Linear Sequence `.index(...)` Lookup Inside Loop or Comprehension",
        required_relation=(
            "Do not call `<sequence>.index(item)` on a loop-invariant sequence inside a loop or "
            "comprehension over a related sequence (O(N*M) scan); reuse an existing item-to-slot "
            "index map beside it or build a single `{item: i for i, item in enumerate(sequence)}` "
            "lookup dict once before the loop."
        ),
        witness_capabilities=(
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )
    CONSTANT_KEY_DEFERRED_CALLBACK_OVERWRITE = (
        176,
        "Repeated Constant-Key Deferred Callback Overwrite",
        (
            "Do not register multiple distinct deferred callbacks under the same constant "
            "string key in a single-slot dict store when each write may represent a separate "
            "occurrence that must survive until drain; keep constant keys for true latest-state "
            "snapshots and give occurrence-oriented callbacks a unique per-call token or explicit "
            "queue semantics."
        ),
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    THIN_LEAF_CREATION = _pattern(
        stable_id=177,
        display_name="Thin-Leaf Class Creation in Dense Family (Classitis Birth Gate)",
        required_relation=(
            "Do not mint new thin subclasses or DTOs (0-2 data fields, no non-trivial "
            "methods) into an already-dense family when an Enum variant or optional field "
            "on the existing owner carries the same information (IMPL-13)."
        ),
        witness_capabilities=(
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.PROVENANCE,
        ),
    )

    MRO_DISPATCH_INCOMPATIBLE_HANDLER_RETURN = _pattern(
        stable_id=178,
        display_name="MroDispatch @handles Handler Returns Incompatible Type",
        required_relation=(
            "A class inheriting MroDispatch whose dispatch() loop is called enforces "
            "MroDispatch.replace_value: every @handles(EventType) handler must return "
            "None, self.DISCARD, or an instance preserving the handled event type "
            "(BOUND-7 / IMPL-10)."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    PSEUDO_ABSTRACT_METHOD = _pattern(
        stable_id=179,
        display_name="Pseudo-Abstract Method Without Enforced ABC Contract",
        required_relation=(
            "Abstract contract methods must inherit ABC (or ABCMeta) and be decorated with "
            "@abstractmethod so missing implementations fail at instantiation time instead of "
            "raising NotImplementedError at runtime."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    DATACLASS_FACTORY_OMITS_DEFAULTED_FIELD = _pattern(
        stable_id=180,
        display_name="Same-Type Dataclass Factory Silently Drops Defaulted Field",
        required_relation=(
            "A dataclass factory or transform returning its own type must explicitly forward or "
            "populate declared defaulted fields (or use dataclasses.replace) rather than silently "
            "reverting them to defaults."
        ),
        witness_capabilities=(
            CapabilityTag.FAIL_LOUD_CONTRACTS,
            CapabilityTag.AUTHORITATIVE_DISPATCH,
        ),
    )

    INTRA_CLASS_NEAR_DUPLICATE_SIBLING_METHODS = _pattern(
        stable_id=181,
        display_name="Intra-Class Near-Duplicate Sibling Methods",
        required_relation=(
            "Sibling methods on the same class executing the same multi-step state machine with "
            "minor input differences must share one parameterized helper instead of duplicating "
            "the control-flow body."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    SPLIT_PREDICATE_FEATURE_ENVY = _pattern(
        stable_id=182,
        display_name="Split-Predicate Feature-Envy Invariant Check",
        required_relation=(
            "Callers that repeatedly extract multiple scalar bounds from the same owner object "
            "and re-implement the same boolean bound check inline must delegate to one predicate "
            "method owned by that object."
        ),
        witness_capabilities=(
            CapabilityTag.AUTHORITATIVE_DISPATCH,
            CapabilityTag.NOMINAL_IDENTITY,
        ),
    )

    is_micro_split: bool

    def __new__(
        cls,
        stable_id: int,
        display_name: str,
        required_relation: str,
        witness_capabilities: tuple[CapabilityTag, ...],
        is_micro_split: bool = False,
    ) -> PatternId:
        member = int.__new__(cls, stable_id)
        member._value_ = stable_id
        member.display_name = display_name
        member.required_relation = required_relation
        member.witness_capabilities = witness_capabilities
        member.is_micro_split = is_micro_split
        return member

    def diff_delta_key(self, finding, primary):
        if self is PatternId.DEAD_MODULE:
            return (finding.detector_id, str(finding.pattern_id.value), finding.title, '' if primary is None else primary.file_path)
        return (finding.detector_id, str(finding.pattern_id.value), finding.title, '' if primary is None else primary.file_path, '' if primary is None else primary.symbol)
