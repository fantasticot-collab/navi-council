"""Fixed proof-only challenge. No model call, no general proxy, no budget admission."""
import hashlib,hmac,json,os,re,time
HEX=re.compile(r"[a-f0-9]{64}\Z")
CALLBACK="https://navi-scheduler-lab.fantasticot.workers.dev/lab/auth/callback"
def mac(key,domain,raw):
    return hmac.new(key.encode(),domain.encode()+b"\n"+raw,hashlib.sha256).hexdigest()
def verify(key,domain,raw,sig):
    return isinstance(sig,str) and bool(HEX.fullmatch(sig)) and hmac.compare_digest(mac(key,domain,raw),sig)
def parse(raw,now):
    d=json.loads(raw)
    if not isinstance(d,dict) or type(d.get("version")) is not int or d["version"]!=1 or d.get("purpose")!="NAVI_AUTH_ONLY" or not isinstance(d.get("nonce"),str) or not HEX.fullmatch(d["nonce"]) or type(d.get("expiresAt")) is not int or not now<d["expiresAt"]<=now+120000 or ((now//60000+540)%1440)+2>720: raise ValueError("invalid")
    canonical=json.dumps({"version":1,"purpose":"NAVI_AUTH_ONLY","nonce":d["nonce"],"expiresAt":d["expiresAt"]},separators=(",",":")).encode()
    if raw!=canonical:raise ValueError("noncanonical")
    return d
class AuthProof:
    def __init__(self,app,client_provider,*,clock=lambda:int(time.time()*1000)):
        self.app=app;self.client_provider=client_provider;self.clock=clock
    async def __call__(self,scope,receive,send):
        if scope.get("type")!="http" or scope.get("path")!="/lab/auth/preflight":return await self.app(scope,receive,send)
        async def reply(status,obj):
            await send({"type":"http.response.start","status":status,"headers":[(b"content-type",b"application/json"),(b"cache-control",b"no-store")]})
            await send({"type":"http.response.body","body":json.dumps(obj,separators=(",",":")).encode()})
        req=os.getenv("NAVI_SCHEDULER_LAB_REQUEST_SECRET","");cb=os.getenv("NAVI_SCHEDULER_LAB_CONSUME_SECRET","")
        if os.getenv("NAVI_AUTH_PREFLIGHT_ENABLED")!="true" or not HEX.fullmatch(req) or not HEX.fullmatch(cb) or req==cb:return await reply(403,{"status":"HOLD"})
        hdr=scope.get("headers",[]);sigs=[v for k,v in hdr if k.lower()==b"x-navi-auth-signature"]
        if scope.get("method")!="POST" or scope.get("query_string") or len(sigs)!=1 or [v for k,v in hdr if k.lower()==b"content-type"]!=[b"application/json"]:return await reply(403,{"status":"DENIED"})
        try:
            sig=sigs[0].decode("ascii");chunks=[];size=0
            while True:
                m=await receive()
                if m.get("type")!="http.request":return
                b=m.get("body",b"");size+=len(b)
                if size>1024:return await reply(413,{"status":"DENIED"})
                chunks.append(b)
                if not m.get("more_body"):break
            raw=b"".join(chunks);d=parse(raw,self.clock())
            if not verify(req,"NAVI-AUTH-FORWARD-v1",raw,sig):return await reply(403,{"status":"DENIED"})
        except (ValueError,TypeError,UnicodeError):return await reply(403,{"status":"DENIED"})
        try:
            client=self.client_provider()
            remaining=min(10.0,(d["expiresAt"]-self.clock())/1000)
            if client is None or remaining<=0:raise ValueError("unavailable")
            r=await client.post(CALLBACK,content=raw,headers={"Content-Type":"application/json","X-Navi-Auth-Signature":mac(cb,"NAVI-AUTH-CALLBACK-v1",raw)},timeout=remaining,follow_redirects=False)
            if r.status_code!=200 or len(r.content)>1024 or self.clock()>=d["expiresAt"]:raise ValueError("callback rejected")
            out=r.json()
            if out.get("status")!="CALLBACK_VERIFIED" or not verify(req,"NAVI-AUTH-CALLBACK-RETURN-v1",raw,out.get("proof")):raise ValueError("callback proof")
            return await reply(200,{"status":"AUTH_VERIFIED","proof":mac(cb,"NAVI-AUTH-RETURN-v1",raw)})
        except Exception:return await reply(503,{"status":"AUTH_UNKNOWN"})
