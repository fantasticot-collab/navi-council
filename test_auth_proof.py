import asyncio,json,os,unittest
from unittest.mock import patch
from auth_proof import AuthProof,mac,CALLBACK
NOW=1797639600000 # overridden below with explicit UTC time
from datetime import datetime,timezone
NOW=int(datetime(2026,12,19,0,20,tzinfo=timezone.utc).timestamp()*1000)
REQ='12'*32;CB='34'*32
RAW=json.dumps({"version":1,"purpose":"NAVI_AUTH_ONLY","nonce":"ab"*32,"expiresAt":NOW+90000},separators=(",",":")).encode()
class Reply:
    status_code=200
    def __init__(self,raw):
        self.data={"status":"CALLBACK_VERIFIED","proof":mac(REQ,"NAVI-AUTH-CALLBACK-RETURN-v1",raw)}
        self.content=json.dumps(self.data).encode()
    def json(self):return self.data
class Client:
    def __init__(self):self.calls=0
    async def post(self,url,*,content,headers,timeout,follow_redirects):
        assert url==CALLBACK and headers["X-Navi-Auth-Signature"]==mac(CB,"NAVI-AUTH-CALLBACK-v1",content) and follow_redirects is False
        self.calls+=1;return Reply(content)
async def base(scope,receive,send):
    await send({"type":"http.response.start","status":200,"headers":[]});await send({"type":"http.response.body","body":b"BASE"})
async def call(app,path="/lab/auth/preflight",raw=RAW,sig=None):
    out=[]
    async def receive():return {"type":"http.request","body":raw}
    async def send(m):out.append(m)
    await app({"type":"http","path":path,"method":"POST","query_string":b"","headers":[(b"content-type",b"application/json"),(b"x-navi-auth-signature",(sig or mac(REQ,"NAVI-AUTH-FORWARD-v1",raw)).encode())]},receive,send)
    return out
class Tests(unittest.TestCase):
    def test_signature_and_return(self):
        c=Client();a=AuthProof(base,lambda:c,clock=lambda:NOW)
        with patch.dict(os.environ,{"NAVI_AUTH_PREFLIGHT_ENABLED":"true","NAVI_SCHEDULER_LAB_REQUEST_SECRET":REQ,"NAVI_SCHEDULER_LAB_CONSUME_SECRET":CB}):
            out=asyncio.run(call(a));self.assertEqual(out[0]["status"],200)
            self.assertEqual(json.loads(out[1]["body"]),{"status":"AUTH_VERIFIED","proof":mac(CB,"NAVI-AUTH-RETURN-v1",RAW)})
            self.assertEqual(c.calls,1)
            out=asyncio.run(call(a,sig='0'*64));self.assertEqual(out[0]["status"],403);self.assertEqual(c.calls,1)
            out=asyncio.run(call(a,raw=RAW+b' '));self.assertEqual(out[0]["status"],403)
            out=asyncio.run(call(a,path="/health"));self.assertEqual(out[1]["body"],b"BASE")
    def test_disabled_no_callback(self):
        c=Client();a=AuthProof(base,lambda:c,clock=lambda:NOW)
        with patch.dict(os.environ,{"NAVI_AUTH_PREFLIGHT_ENABLED":"false","NAVI_SCHEDULER_LAB_REQUEST_SECRET":REQ,"NAVI_SCHEDULER_LAB_CONSUME_SECRET":CB}):
            self.assertEqual(asyncio.run(call(a))[0]["status"],403);self.assertEqual(c.calls,0)
    def test_review_remains_closed(self):
        from council_lab_app import mount_lab
        class Council:http_client=None
        with patch.dict(os.environ,{"NAVI_AUTH_PREFLIGHT_ENABLED":"true","NAVI_SCHEDULER_LAB_ENABLED":"true","NAVI_SCHEDULER_LAB_REQUEST_SECRET":REQ,"NAVI_SCHEDULER_LAB_CONSUME_SECRET":CB}):
            self.assertEqual(asyncio.run(call(mount_lab(Council(),base,activation_allowed=False),path="/lab/scheduler-review"))[0]["status"],403)
