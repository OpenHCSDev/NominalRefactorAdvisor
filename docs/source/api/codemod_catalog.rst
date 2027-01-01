Codemod Catalog
===============

Quotient-oracle-verified algebraic morphisms and query verbs:

- ``nra codemod add-param`` (``AddParamOperation``): Add a parameter (or strip = None default via --require) across a function/method family and update callers (--at-callers EXPR).
- ``nra codemod chain`` (``ChainFixpointOperation``): Compose quotient-merge, collapse-hierarchy, dissolve-data-leaves, dissolve-single-owner, factor-c3-providers, and descend-type-switch to fixpoint.
- ``nra codemod collapse-hierarchy`` (``CollapseHierarchyOperation``): Collapse single-consumer base/mixin classes into their sole subclass with exact C3 diamond left-shadowing and G^req registration proofs.
- ``nra codemod delete-member`` (``DeleteMemberOperation``): Delete a non-dunder class member and pure self.<member> initializers after proving zero remaining typed/untyped reads, getattr probes, or constructor kwargs.
- ``nra codemod descend-type-switch`` (``PolymorphicDescentOperation``): Descend closed top-level isinstance return ladders onto virtual methods of the tested classes.
- ``nra codemod dissolve-data-leaves`` (``DissolveDataLeafFamilyOperation``): Replace zero-method, zero-G^req explicit or dynamic dataclass leaf subclasses (Thm. 3.2 chi=1, Thm. 4.8 i_L=i_P) with direct immutable instances of their nominal parent.
- ``nra codemod dissolve-single-owner`` (``DissolveSingleOwnerOperation``): Dissolve Theorem 4.6 stateless namespace classes into module functions and push single-receiver action wrappers W(r: T) ->> T directly onto T.
- ``nra codemod eliminate-declaration-classes`` (``EliminateMetaAffixOperation``): Collapse cycle-free unary sidecars, detached class namespaces, and 1-field identity boxes; strip *Declaration*.
- ``nra codemod factor-c3-providers`` (``C3ProviderFactorOperation``): Factor shared and crossing capability bundles (M x N -> M + N) into C3 provider mixins with zero Figure 3 RoutedA field forwarding.
- ``nra codemod hoist-restated-payload`` (``HoistRestatedPayloadOperation``): Hoist identical typed fields restated across all direct subclasses onto their shared @dataclass parent (Paper 1 Thm. 4.3 e_H -> 0 & Thm. 4.14 b = 1).
- ``nra codemod move`` (``MoveModuleOperation``): Relocate or merge (--into-existing) a module file and update all import edges.
- ``nra codemod move-package`` (``MovePackageOperation``): Relocate a package subtree atomically (including --into-existing and --mutate-siblings).
- ``nra codemod move-symbol`` (``MoveSymbolOperation``): Carve top-level declaration(s) and exclusive private helpers to a destination module.
- ``nra codemod normalize-declarations`` (``DynamicNormalizeOperation``): Materialize dynamic class-factory calls into explicit nominal Python class blocks.
- ``nra codemod promote-local-imports`` (``PromoteLocalImportsOperation``): Promote cycle-free function-local and TYPE_CHECKING imports to module top and prune emptied TYPE_CHECKING blocks.
- ``nra codemod quotient-merge`` (``QuotientMergeOperation``): Collapse Theorem 4.8 (m_A = m_B) duplicate nominal classes and delete certified dead trees.
- ``nra codemod rebase-class`` (``RebaseClassOperation``): Replace <OldBase> with <NewBase> on <TargetClass>, verifying C3 linearization, zero new lookup conflicts, dataclass field order, and member-winner preservation.
- ``nra codemod rename-member`` (``RenameMemberOperation``): Rename a class field, attribute, or method across its nominal family and call sites.
- ``nra codemod rename-param`` (``RenameParamOperation``): Rename a parameter across a function or method family (MRO + subclasses) and keyword callers.
- ``nra codemod rename-symbol`` (``RenameSymbolOperation``): Rename a module-level class, function, or variable across declarations and importers.
- ``nra codemod replace-pattern`` (``ReplacePatternOperation``): Rewrite matching AST expression shapes using $VAR metavariables (--add-import, --drop-dead-del).
- ``nra codemod strip-cargo-cult-registry`` (``StripCargoCultRegistryOperation``): Remove unused DeclaredFamily/AutoRegisterMeta bases and affix keywords on classes with <=1 subclass and zero registry consumers (Paper 1 §6.7).

- ``nra query affected`` (``AffectedQueryVerb``): List production and test modules transitively impacted by --diff-base REF or target modules/symbols.
- ``nra query boundary`` (``BoundaryQueryVerb``): Show architectural strata module counts and cross-stratum import edges.
- ``nra query calls`` (``CallsQueryVerb``): List outgoing call sites matching target function/method name(s), optionally restricted to loops (--in-loop).
- ``nra query dead`` (``DeadQueryVerb``): List certified dead explicit/dynamic classes and zero-importer production modules.
- ``nra query deps`` (``DepsQueryVerb``): Show internal module imports and inbound importers (--transitive, --include-local).
- ``nra query external-deps`` (``ExternalDepsQueryVerb``): Summarize external root packages imported by writable production modules.
- ``nra query family-keys`` (``FamilyKeysQueryVerb``): Display DeclaredFamily / AutoRegisterMeta hierarchies, registration hooks, and registered member keys.
- ``nra query field`` (``FieldQueryVerb``): Inspect class declarations, typed receiver distribution, reads, and writes for a field.
- ``nra query file-context`` (``FileContextQueryVerb``): Inspect module imports, inbound reachers, classes (explicit & dynamic), and signatures.
- ``nra query leverage`` (``LeverageQueryVerb``): Compute the disjoint 7-tier Rung-5 removable-class ledger (dead trees, Thm. 4.8 merges, single-consumer collapses, Cartesian products, Thm. 3.2 data leaves, Thm. 4.6 slice/wrappers, mirrors).
- ``nra query mro`` (``MroQueryVerb``): Display C3 linearization, direct/transitive subclasses, and lookup conflicts.
- ``nra query owners`` (``OwnersQueryVerb``): Find owning classes, methods, and functions ranked by domain keyword coverage.
- ``nra query parallel-paths`` (``ParallelPathsQueryVerb``): Identify Figure 3 RoutedA field-forwarding routes (dom phi) and callable-slot erasures.
- ``nra query producers`` (``ProducersQueryVerb``): Locate constructor calls, @classmethod factories, and functions returning <ClassName> or its subtypes.
- ``nra query reachers`` (``ReachersQueryVerb``): List modules, callers, and subclasses that import or reference a target.
- ``nra query shared-members`` (``SharedMembersQueryVerb``): Compute closed shared-member bicliques and exact single-inheritance gap d_down + e_H.
- ``nra query sinks`` (``SinksQueryVerb``): Trace inter-procedural cuda/disk/proc/net side-effect sinks ([IN-LOOP] vs [OUTSIDE-LOOP]) or list dependency-DAG leaf modules and dead classes.
- ``nra query slice`` (``SliceQueryVerb``): Compute intra-module declaration SCCs and private helper closure for move-symbol.
- ``nra query stale-members`` (``StaleMembersQueryVerb``): Find attribute reads on closed first-party receivers whose family declares no such member.
- ``nra query symbol`` (``SymbolQueryVerb``): Trace declaration (including Class.method & nested defs), typed refs, and --source.
