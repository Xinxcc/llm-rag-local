from ..config import Settings
from .base import Providers


def build_providers(settings: Settings) -> Providers:
    """Pick the implementation from RAG_BACKEND. Imports are lazy so each
    deployment only needs the SDKs of the backend it actually uses."""
    if settings.backend == "azure":
        from .azure import build

        return build(settings)
    from .local import build

    return build(settings)
