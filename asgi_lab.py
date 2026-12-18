"""Optional isolated ASGI route. All other traffic goes to unchanged existing app.
Do not mount in service before separate deployment approval and adapter verification.
"""
import json
from machine_receiver import handle

class SchedulerLabEndpoint:
    def __init__(self, existing_app, *, config, authority=None, review=None):
        self.existing_app=existing_app; self.config=config; self.authority=authority; self.review=review
    async def __call__(self,scope,receive,send):
        if scope.get("type")!="http" or scope.get("path")!="/lab/scheduler-review":
            return await self.existing_app(scope,receive,send)
        async def reply(status,value):
            await send({"type":"http.response.start","status":status,"headers":[(b"content-type",b"application/json"),(b"cache-control",b"no-store")]})
            await send({"type":"http.response.body","body":json.dumps(value,separators=(",",":")).encode()})
        if self.config.get("enabled") is not True: return await reply(403,{"status":"HOLD"})
        if scope.get("method")!="POST" or scope.get("query_string",b""): return await reply(400,{"status":"INVALID"})
        headers=scope.get("headers",[])
        sigs=[v for k,v in headers if k.lower()==b"x-navi-lab-signature"]
        ct=[v for k,v in headers if k.lower()==b"content-type"]
        if len(sigs)!=1 or ct!=[b"application/json"]: return await reply(403,{"status":"DENIED"})
        try: signature=sigs[0].decode("ascii")
        except UnicodeError: return await reply(403,{"status":"DENIED"})
        chunks=[]; size=0
        while True:
            msg=await receive()
            if msg.get("type")!="http.request": return
            b=msg.get("body",b"")
            if not isinstance(b,bytes): return await reply(400,{"status":"INVALID"})
            size+=len(b)
            if size>2048: return await reply(413,{"status":"TOO_LARGE"})
            chunks.append(b)
            if not msg.get("more_body",False): break
        status,result=await handle(body=b"".join(chunks),signature=signature,secret=self.config.get("secret"),enabled=True,authority=self.authority,review=self.review)
        return await reply(status,result)
