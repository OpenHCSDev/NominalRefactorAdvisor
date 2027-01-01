Detector Catalog
================

Registered TOSEM Paper 1 Rung-5 structural laws:

- ``binary_nominalization_triad`` (``BinaryNominalizationLaw``): Closed 3-class root + 2-leaf trivial triad manufactures nominal hierarchy for 1 bit (T | None / bool)
- ``broad_swallow`` (``BroadExceptionSwallowLaw``): Broad exception handler drops error without re-raise or nominal error carrier
- ``callable_slot_erasure`` (``CallableSlotErasureLaw``): Callable slot or Enum lambda erases nominal subclass polymorphism
- ``cargo_cult_declared_family`` (``CargoCultDeclaredFamilyLaw``): Class inherits DeclaredFamily/AutoRegisterMeta with <=1 subclass and zero registry consumers
- ``cartesian_class_product`` (``CartesianProductClassExplosionLaw``): Pre-enumerated product or constant-delta wrapper class multiplies nominal types (M x N)
- ``data_leaf_classitis`` (``HomogeneousDataLeafFamilyLaw``): Zero-computation leaf class manufactures a nominal type for an instance of its parent
- ``dataclass_field_order_error`` (``DataclassFieldOrderLaw``): Positional dataclass inheritance places non-default field after default field
- ``dead_class`` (``DeadNominalClassLaw``): Class has zero live references, live subclasses, or active registry consumers
- ``declaration_class_antipattern`` (``MetaSyntacticClassNameLaw``): Class name embeds meta-syntactic `Declaration` or reifies a `b >= 2` companion split
- ``deferred_callback_collision`` (``DeferredCallbackKeyCollisionLaw``): Duplicate or loop-invariant constant key silently overwrites a deferred callback slot
- ``dormant_abstractmethod`` (``DormantAbstractMethodLaw``): Class declares @abstractmethod without ABC/ABCMeta in its MRO
- ``duplicate_nominal_class`` (``DuplicateNominalClassLaw``): Classes declare identical members and bases with no distinct nominal identity
- ``dynamic_class_factory`` (``DynamicClassFactoryLaw``): Nominal class constructed dynamically via runtime factory call
- ``field_shadows_parent_method`` (``FieldShadowsParentMethodLaw``): Subclass field or data attribute shadows an inherited callable method on its MRO
- ``foreign_type_switch`` (``ForeignTypeSwitchLaw``): External type-switch branches across >=2 first-party classes outside their owner
- ``half_override_paired_contract`` (``HalfOverrideContractViolationLaw``): Class implements only one half of an intrinsically coupled Python protocol pair
- ``hidden_import`` (``HiddenLocalImportLaw``): Function-local first-party import hides module dependency without closing an import cycle
- ``horizontal_c3_conflict`` (``HorizontalC3ConflictLaw``): Sibling C3 join classes invert horizontal precedence for incomparable concrete providers
- ``intra_module_parameter_bag`` (``IntraModuleParameterBagLaw``): Zero-method intra-module parameter bag packs arguments for <=2 local functions (Fig. 4(b))
- ``java_getter_setter_slop`` (``GetterSetterWrapperSlopLaw``): Trivial Java-style get_x/set_x wrapper violates Python descriptor interface invariance (Prop. 4.22)
- ``manual_product_enumeration`` (``C3CrossingProductLaw``): Classes manually enumerate a crossing product of capabilities
- ``missing_mixin`` (``SharedMemberDuplicationLaw``): Classes copy-paste identical concrete members without a shared C3 provider
- ``non_exception_except_handler`` (``NonExceptionHandlerLaw``): Exception handler catches a nominal class that does not inherit from BaseException
- ``own_type_test`` (``OwnFamilyTypeTestLaw``): Hierarchy tests its own nominal subtype instead of virtual open recursion
- ``restated_variant_payload`` (``RestatedVariantPayloadLaw``): Sibling subclasses restate identical typed fields instead of inheriting once from their parent (b = 1)
- ``routed_forwarding_wrapper`` (``RoutedForwardingWrapperLaw``): Class routes shared methods through field forwarding outside inheritance (dom phi)
- ``semantic_mirror_without_descent`` (``SemanticMirrorCarrierLaw``): Parallel record or field carrier mirrors typed fields without C3 inheritance descent
- ``severed_cooperative_super`` (``SeveredCooperativeSuperLaw``): Method override severs a cooperative C3 super() chain across ancestor providers
- ``shadow_declared_family_side_table`` (``ShadowDeclaredFamilySideTableLaw``): External dictionary side-table shadows first-party nominal class dispatch
- ``silent_fallback`` (``SilentFallbackMaskingLaw``): getattr/hasattr on a closed first-party type masks nominal MRO contract or probes subclasses
- ``single_consumer_hierarchy`` (``SingleConsumerHierarchyLaw``): Uninstantiated base or mixin class has only one live subclass (m_B = m_C)
- ``single_owner_slice_class`` (``SingleOwnerSliceClassLaw``): Single-owner slice class, stateless namespace, or ephemeral wrapper adds nominal indirection
- ``stale_member_read`` (``StaleMemberReadLaw``): Attribute read accesses a member absent from the receiver's entire nominal family
- ``stratum_violation`` (``StratumDependencyViolationLaw``): Module imports from an unpermitted higher or peer architectural stratum
