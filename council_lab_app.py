"""Separate launch entrypoint for isolated integration; normal server.app stays unchanged.
No route activation by default. Never use the user's existing OAuth/API tokens as lab secrets.
"""
import os, re
import server as council
from asgi_lab import SchedulerLabEndpoint
from council_adapters import make_authority,make_review
HEX=re.compile(r"[a-f0-9]{64}\Z")
request_secret=os.getenv("NAVI_SCHEDULER_LAB_REQUEST_SECRET","")
consume_secret=os.getenv("NAVI_SCHEDULER_LAB_CONSUME_SECRET","")
enabled=(os.getenv("NAVI_SCHEDULER_LAB_ENABLED","false")=="true" and bool(HEX.fullmatch(request_secret)) and bool(HEX.fullmatch(consume_secret)) and request_secret!=consume_secret)
async def authority(grant):
    return await make_authority(council.http_client,consume_secret)(grant)
app=SchedulerLabEndpoint(council.app,config={"enabled":enabled,"secret":request_secret},authority=authority,review=make_review(council))
