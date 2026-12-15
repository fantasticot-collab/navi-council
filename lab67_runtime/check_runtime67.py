"""Synthetic integration smoke test only; no production values, external calls or deploy."""
import os, sys, pathlib, time, hashlib, socket, types, importlib.util, importlib.metadata
from contextlib import ExitStack
from unittest.mock import patch
from tempfile import TemporaryDirectory

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from build_candidate61 import build, FLAGS

# Fail before executing candidate if original checkout differs.
original=(ROOT/'server.py').read_bytes()
assert hashlib.sha1(b'blob '+str(len(original)).encode()+b'\0'+original).hexdigest()=='94e51c4a7b0a36b6707ccc1058c4c720548fa746'
gk=(ROOT/'gatekeeper.py').read_bytes()
assert hashlib.sha1(b'blob '+str(len(gk)).encode()+b'\0'+gk).hexdigest()=='54fab39134cd5f45ab9265999a82ca7464557aaf'
from starlette.testclient import TestClient
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt

attempt='lab67-synthetic-check'
client='synthetic-lab67.apps.googleusercontent.com'
now=int(time.time())
plan={**dict.fromkeys(FLAGS,True),'attempt':attempt,'start_utc':now,'end_utc':now+600,'client_id_sha256':hashlib.sha256(client.encode()).hexdigest()}
source=build((HERE/'server_disabled.py').read_bytes(),plan,now=now)
key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
network_attempts=[]
def denied(*args,**kwargs):
    network_attempts.append(1)
    raise RuntimeError('external network disabled in smoke test')

env={'GEMINI_API_KEY':'synthetic-no-network','OAUTH_ISSUER':'https://issuer.invalid/','OAUTH_AUDIENCE':'https://navi-council.onrender.com/mcp','ALLOWED_USER_ID':'synthetic-owner','M0B_CLIENT_ID':client,'M0B_CLIENT_SECRET':'synthetic-no-google-secret','M0B_OWNER_EMAIL':'synthetic@example.invalid','M0B_OPERATOR_TICKET':'A'*43}
with TemporaryDirectory() as tmp, ExitStack() as stack:
    stack.enter_context(patch.dict(os.environ,env,clear=True))
    for name in ('connect','connect_ex'):
        stack.enter_context(patch.object(socket.socket,name,denied))
    stack.enter_context(patch.object(socket,'getaddrinfo',denied))
    p=pathlib.Path(tmp)/'candidate67.py'; p.write_bytes(source)
    spec=importlib.util.spec_from_file_location('candidate67',p)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod) # actual FastMCP and Gatekeeper; no module stubs
    assert mod._m0b_runtime.enabled and mod._m0b_runtime.state=='CLOSED'
    mod.jwks.get_signing_key_from_jwt=lambda token:types.SimpleNamespace(key=key.public_key()) # synthetic issuer keys only
    token=jwt.encode({'iss':mod.ISSUER,'aud':mod.AUDIENCE,'sub':mod.ALLOWED_USER_ID,'exp':int(time.time())+300,'scope':mod.REQUIRED_SCOPE},key,algorithm='RS256')
    headers={'Authorization':'Bearer '+token,'Accept':'application/json, text/event-stream'}
    with TestClient(mod.app,base_url='https://navi-council.onrender.com') as http:
        assert http.get('/health').json()=={'status':'ok'}
        assert http.get('/oauth/google/start').status_code==403
        assert http.post('/mcp',json={}).status_code==401
        def rpc(method,params,ident):
            h=dict(headers)
            r=http.post('/mcp',headers=h,json={'jsonrpc':'2.0','id':ident,'method':method,'params':params})
            assert r.status_code==200, 'MCP HTTP '+str(r.status_code)
            result=r.json();assert 'error' not in result,'MCP JSON-RPC error'
            return result['result']
        init=rpc('initialize',{'protocolVersion':'2025-06-18','capabilities':{},'clientInfo':{'name':'lab67','version':'1'}},1)
        headers['MCP-Protocol-Version']=init['protocolVersion']
        r=http.post('/mcp',headers=headers,json={'jsonrpc':'2.0','method':'notifications/initialized'})
        assert r.status_code in (200,202,204)
        def tool(question,ident):
            import json
            result=rpc('tools/call',{'name':'consult_gemini','arguments':{'question':question}},ident)
            assert not result.get('isError',False),'MCP tool failed'
            if 'structuredContent' in result:
                value=result['structuredContent']
                return value.get('result',value)
            return json.loads(result['content'][0]['text'])
        assert tool('[M0B_ARM] '+attempt,2)['classification']=='ARMED'
        assert http.get('/oauth/google/start').status_code==200
        result=tool('[M0B_RESULT] '+attempt,3)
        assert result['classification']=='HOLD_INCOMPLETE_NOT_STOP_PROOF'
        assert result['server_attempts']==[]
        assert result.get('api_attempts')=={} and result.get('api_events')==[]
        assert http.get('/oauth/google/start').status_code==403
    assert network_attempts==[], 'unexpected external network attempt'
print('LAB67 FULL RUNTIME SYNTHETIC SMOKE PASS')
print('Python',sys.version.split()[0])
for name in ('mcp','httpx','uvicorn','PyJWT','cryptography','anyio','pydantic','sse-starlette','starlette'):
    print(name,importlib.metadata.version(name))
