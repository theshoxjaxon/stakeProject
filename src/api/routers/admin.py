"""Platform-operator routes. Mounted at /v1/admin by src/api/__init__.py.

Every route here requires require_platform_admin: an owner/admin of the
organization named by PLATFORM_ADMIN_ORG_ID. Nobody else, on any plan.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src import config
from src.api.deps import (
    Principal,
    client_ip,
    forwarded_chain,
    require_platform_admin,
)

router = APIRouter()


@router.get("/debug/client-ip")
def debug_client_ip(
    request: Request,
    principal: Principal = Depends(require_platform_admin),
) -> dict:
    """What the rate limiters will key on for THIS request.

    One-off deploy check for TRUSTED_PROXY_HOPS: call it with a spoofed
    `X-Forwarded-For: 1.2.3.4` and compare. If `client_ip` is your real address,
    the setting is right; if it is 1.2.3.4 or a proxy's address, adjust it.
    Returns the hop count and the chosen address only — no other headers.
    Delete this module once the value is verified.
    """
    return {
        "x_forwarded_for_hops": len(forwarded_chain(request)),
        "trusted_proxy_hops": config.TRUSTED_PROXY_HOPS,
        "client_ip": client_ip(request),
    }
