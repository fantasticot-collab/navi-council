"""Machine-only lab entrypoint factory, with explicit deployment activation lock."""
import os, re
from asgi_lab import SchedulerLabEndpoint
from auth_proof import AuthProof
from auth_repair import AuthRepair
from council_adapters import make_authority,make_review
HEX=re.compile(r"[a-f0-9]{64}\Z")

def mount_lab(council, existing_app, *, activation_allowed=False):
    request_secret=os.getenv("NAVI_SCHEDULER_LAB_REQUEST_SECRET","")
    consume_secret=os.getenv("NAVI_SCHEDULER_LAB_CONSUME_SECRET","")
    enabled=(activation_allowed is True and os.getenv("NAVI_SCHEDULER_LAB_ENABLED","false")=="true" and bool(HEX.fullmatch(request_secret)) and bool(HEX.fullmatch(consume_secret)) and request_secret!=consume_secret)
    async def authority(grant):
        return await make_authority(council.http_client,consume_secret)(grant)
    lab=SchedulerLabEndpoint(existing_app,config={"enabled":enabled,"secret":request_secret if enabled else ""},authority=authority,review=make_review(council))
    return AuthRepair(AuthProof(lab,lambda:council.http_client))
