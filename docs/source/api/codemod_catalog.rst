Codemod Catalog
===============

Quotient-oracle-verified algebraic morphisms and query verbs:

- ``nra codemod chain`` (``ChainFixpointOperation``): Compose quotient-merge, collapse-hierarchy, factor-c3-providers, and descend-type-switch to fixpoint.
- ``nra codemod collapse-hierarchy`` (``CollapseHierarchyOperation``): Collapse single-consumer base/mixin classes into their sole subclass with exact C3 diamond left-shadowing and G^req registration proofs.
- ``nra codemod descend-type-switch`` (``PolymorphicDescentOperation``): Descend closed top-level isinstance return ladders onto virtual methods of the tested classes.
- ``nra codemod factor-c3-providers`` (``C3ProviderFactorOperation``): Factor shared and crossing capability bundles (M x N -> M + N) into C3 provider mixins with zero Figure 3 RoutedA field forwarding.
- ``nra codemod move`` (``MoveModuleOperation``): Relocate or merge (--into-existing) a module file and update all import edges.
- ``nra codemod move-package`` (``MovePackageOperation``): Relocate a package subtree atomically (including --into-existing and --mutate-siblings).
- ``nra codemod move-symbol`` (``MoveSymbolOperation``): Carve top-level declaration(s) and exclusive private helpers to a destination module.
- ``nra codemod normalize-declarations`` (``DeclarationNormalizeOperation``): Materialize dynamic class-factory calls into explicit nominal Python class blocks.
- ``nra codemod quotient-merge`` (``QuotientMergeOperation``): Collapse Theorem 4.8 (m_A = m_B) duplicate nominal classes and delete certified dead classes.
- ``nra codemod rename-member`` (``RenameMemberOperation``): Rename a class field, attribute, or method across its nominal family and call sites.
- ``nra codemod rename-symbol`` (``RenameSymbolOperation``): Rename a module-level class, function, or variable across declarations and importers.

- ``nra query boundary`` (``BoundaryQueryVerb``): Show architectural strata module counts and cross-stratum import edges.
- ``nra query dead`` (``DeadQueryVerb``): List certified dead explicit/dynamic classes and zero-importer production modules.
- ``nra query external-deps`` (``ExternalDepsQueryVerb``): Summarize external root packages imported by writable production modules.
- ``nra query field`` (``FieldQueryVerb``): Inspect class declarations, typed receiver distribution, reads, and writes for a field.
- ``nra query file-context`` (``FileContextQueryVerb``): Inspect module imports,inbound reachers, classes (explicit & dynamic), and signatures.
- ``nra query leverage`` (``LeverageQueryVerb``): Rank Theorem 4.8 merges, dead explicit/dynamic classes, single-consumer collapses, and C3 biclique factorizations by compression gain.
- ``nra query mro`` (``MroQueryVerb``): Display C3 linearization, direct/transitive subclasses, and lookup conflicts.
- ``nra query owners`` (``OwnersQueryVerb``): Find owning classes, methods, and functions ranked by domain keyword coverage.
- ``nra query parallel-paths`` (``ParallelPathsQueryVerb``): Identify Figure 3 RoutedA field-forwarding routes (dom phi) and callable-slot erasures.
- ``nra query reachers`` (``ReachersQueryVerb``): List modules, callers, and subclasses that import or reference a target.
- ``nra query shared-members`` (``SharedMembersQueryVerb``): Compute closed shared-member bicliques and exact single-inheritance gap d_down + e_H.
- ``nra query sinks`` (``SinksQueryVerb``): Trace inter-procedural cuda/disk/proc/net side-effect sinks ([IN-LOOP] vs [OUTSIDE-LOOP]) or list dependency-DAG leaf modules and dead classes.
- ``nra query slice`` (``SliceQueryVerb``): Compute intra-module declaration SCCs and private helper closure for move-symbol.
- ``nra query stale-members`` (``StaleMembersQueryVerb``): Find attribute reads on closed first-party receivers whose family declares no such member.
- ``nra query symbol`` (``SymbolQueryVerb``): Trace declaration (including Class.method & nested defs), typed refs, and --source.
