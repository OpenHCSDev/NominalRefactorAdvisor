Detector Catalog
================

Registered TOSEM Paper 1 Rung-5 structural laws:

- ``broad_swallow`` (``BroadExceptionSwallowLaw``): Broad exception handler drops error without re-raise or nominal error carrier
- ``callable_slot_erasure`` (``CallableSlotErasureLaw``): Callable slot or Enum lambda erases nominal subclass polymorphism
- ``dataclass_field_order_error`` (``DataclassFieldOrderLaw``): Positional dataclass inheritance places non-default field after default field
- ``dead_class`` (``DeadNominalClassLaw``): Class has zero external references, subclasses, or registration contracts
- ``dormant_abstractmethod`` (``DormantAbstractMethodLaw``): Class declares @abstractmethod without ABC/ABCMeta in its MRO
- ``duplicate_nominal_class`` (``DuplicateNominalClassLaw``): Classes declare identical members and bases with no distinct nominal identity
- ``dynamic_class_factory`` (``DynamicClassFactoryLaw``): Nominal class constructed dynamically via runtime factory call
- ``foreign_type_switch`` (``ForeignTypeSwitchLaw``): External type-switch branches across >=2 first-party classes outside their owner
- ``horizontal_c3_conflict`` (``HorizontalC3ConflictLaw``): Class inherits conflicting concrete implementations from incomparable C3 parents
- ``manual_product_enumeration`` (``C3CrossingProductLaw``): Classes manually enumerate a crossing product of capabilities
- ``missing_mixin`` (``SharedMemberDuplicationLaw``): Classes copy-paste identical concrete members without a shared C3 provider
- ``own_type_test`` (``OwnFamilyTypeTestLaw``): Hierarchy tests its own nominal subtype instead of virtual open recursion
- ``routed_forwarding_wrapper`` (``RoutedForwardingWrapperLaw``): Class routes shared methods through field forwarding outside inheritance (dom phi)
- ``semantic_mirror_without_descent`` (``SemanticMirrorCarrierLaw``): Parallel record or DTO carrier mirrors >=4 typed fields without C3 inheritance descent
- ``shadow_declared_family_side_table`` (``ShadowDeclaredFamilySideTableLaw``): External dictionary side-table shadows first-party nominal class dispatch
- ``single_consumer_hierarchy`` (``SingleConsumerHierarchyLaw``): Base or mixin class has only one subclass and zero external nominal references
- ``stale_member_read`` (``StaleMemberReadLaw``): Attribute read accesses a member absent from the receiver's entire nominal family
- ``stratum_violation`` (``StratumDependencyViolationLaw``): Module imports from an unpermitted higher or peer architectural stratum
