from dataclasses import dataclass
from nominal_refactor_advisor.class_mro import DeclarationMroType
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.native_declarations import ClassNamespaceDeclaration, QualifiedDeclaration
from nominal_refactor_advisor.native_class_mro import NativeClassMroDeclaration
@dataclass(frozen=True)
class ClassNamespaceDelta:
    declaration: ClassNamespaceDeclaration
    added_names: frozenset[str] = frozenset()
    removed_names: frozenset[str] = frozenset()
    @property
    def member_binding_names(self): return self.declaration.member_binding_names - self.removed_names | self.added_names

def class_member_lookup_proof_namespaces(*, _f_mro_type: DeclarationMroType[QualifiedDeclaration], _f_namespace_changes: tuple[ClassNamespaceDelta, ...]) -> tuple[ClassNamespaceDelta, ...]:
    changes = UniqueIdentityIndexAuthority.declarations_by_handle(_f_namespace_changes, lambda change: change.declaration.qualified_name)
    namespaces = []
    for owner in _f_mro_type.__mro__:
        if not isinstance((declaration := (owner.declaration if isinstance(owner, DeclarationMroType) else NativeClassMroDeclaration(owner))), ClassNamespaceDeclaration):
            raise ValueError('MRO class namespace remains unproved')
        if (projection := changes.get(declaration.qualified_name)) is None: projection = ClassNamespaceDelta(declaration)
        if projection.declaration != declaration: raise ValueError('Namespace change has a different declaration identity')
        namespaces.append(projection)
    return tuple(namespaces)

def class_member_lookup_proof_owner_of(member_name: str, *, _f_mro_type: DeclarationMroType[QualifiedDeclaration], _f_namespace_changes: tuple[ClassNamespaceDelta, ...]) -> ClassNamespaceDeclaration | None:
    return next((namespace.declaration for namespace in class_member_lookup_proof_namespaces(_f_mro_type=_f_mro_type, _f_namespace_changes=_f_namespace_changes) if member_name in namespace.member_binding_names), None)

def class_member_lookup_proof_require_owner(member_name: str, expected: ClassNamespaceDeclaration, *, _f_mro_type: DeclarationMroType[QualifiedDeclaration], _f_namespace_changes: tuple[ClassNamespaceDelta, ...]) -> None:
    if (declaration := class_member_lookup_proof_owner_of(member_name, _f_mro_type=_f_mro_type, _f_namespace_changes=_f_namespace_changes)) is None: raise ValueError(f'Replacement member ownership of {member_name!r} remains unproved')
    if declaration != expected: raise ValueError(f'Replacement selects {declaration.qualified_name!r}, a competing member authority for {member_name!r}')
