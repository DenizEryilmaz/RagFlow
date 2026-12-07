"""Server-side RBAC, tenant isolation, classification checks, and cloud egress guard."""
from __future__ import annotations

from ragflow.domain.models import DataClassification, DocumentFamily, Principal

CLOUD_ALLOWED_CLASSIFICATIONS: frozenset[DataClassification] = frozenset({"public", "synthetic"})


class AccessDeniedError(PermissionError):
    """Raised when a principal is not authorized to access a tenant, family, or resource."""


class CloudEgressBlockedError(PermissionError):
    """Raised when non-public/non-synthetic data is routed toward an external cloud provider."""


def check_family_access(principal: Principal, family: DocumentFamily) -> bool:
    """Return True iff principal has tenant, classification, and role/allowlist access to family."""
    if principal.tenant_id != family.tenant_id:
        return False
    if family.data_classification not in principal.allowed_classifications:
        return False
    if principal.explicit_family_allowlist is not None:
        if family.family_id not in principal.explicit_family_allowlist:
            return False
    if family.allowed_roles:
        if not set(principal.roles).intersection(family.allowed_roles):
            return False
    return True


def require_family_access(principal: Principal, family: DocumentFamily) -> None:
    if not check_family_access(principal, family):
        raise AccessDeniedError("Bu belge ailesine erişim yetkiniz yok.")


def assert_cloud_egress_allowed(
    families: list[DocumentFamily],
    *,
    cloud_opt_in: bool,
) -> None:
    """Block any cloud call unless cloud_opt_in is True AND every involved family is public/synthetic."""
    if not cloud_opt_in:
        raise CloudEgressBlockedError("Bulut sağlayıcı çağrısı için açık opt-in gereklidir.")
    for fam in families:
        if fam.data_classification not in CLOUD_ALLOWED_CLASSIFICATIONS:
            raise CloudEgressBlockedError(
                f"Veri sınıflandırması '{fam.data_classification}' olan belgeler bulut API'sine gönderilemez."
            )
