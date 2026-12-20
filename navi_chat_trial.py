"""One public synthetic Navi Chat POST. Existing OAuth/MCP and lab paths unchanged.
Authenticated, durable Site admission, expiry and no retry/fallback.
"""
import asyncio, hashlib, hmac, json, os, re, time
from datetime import datetime, timezone
from collections import Counter

PATH="/navi-chat/v1/trial"
CONSUME_PATH="/api/internal/trial-consume"
SITE_ORIGIN_RE=re.compile(r"https://[a-z0-9-]+\.[a-z0-9-]+\.chatgpt\.site\Z")
QUESTION="1+1はいくつですか？数字だけで答えてください。"
MODEL="gemini-3.5-flash-lite"
TRIAL_ID="NAVI-CHAT-TEST-20261220-01"
KEY_RE=re.compile(r"[a-f0-9]{64}\Z")
RID_RE=re.compile(r"[a-f0-9-]{36}\Z")

def sign(key,domain,raw):
    return hmac.new(key.encode(),domain.encode()+b"\n"+raw,hashlib.sha256).hexdigest()
def available(cfg):
    try:
        return (cfg.get("enabled") is True and KEY_RE.fullmatch(cfg.get("key","")) and
            isinstance(cfg.get("service_token"),str) and bool(cfg["service_token"]) and
            isinstance(cfg.get("site_origin"),str) and SITE_ORIGIN_RE.fullmatch(cfg["site_origin"]) and
            isinstance(cfg.get("until"),int) and time.time()+60<cfg["until"])
    except Exception:return False
def validated(raw,sig,cfg):
    if not available(cfg) or not isinstance(sig,str) or not hmac.compare_digest(sign(cfg["key"],"NAVI-CHAT-TRIAL-v1",raw),sig):
        return None
    try:
        d=json.loads(raw)
        if set(d)!={"trial","request_id","sent_at","question"} or d["trial"]!=TRIAL_ID or d["question"]!=QUESTION or not RID_RE.fullmatch(d["request_id"]) or type(d["sent_at"]) is not int or abs(time.time()-d["sent_at"])>90:return None
    except Exception:return None
    return d
async def consume(council,cfg,d):
    raw=json.dumps({"trial":TRIAL_ID,"request_id":d["request_id"]},separators=(",",":"),ensure_ascii=True).encode()
    res=await council.http_client.post(cfg["site_origin"]+CONSUME_PATH,content=raw,headers={"Content-Type":"application/json","OAI-Sites-Authorization":"Bearer "+cfg["service_token"],"X-Navi-Consume-Signature":sign(cfg["key"],"NAVI-CHAT-TRIAL-CONSUME-v1",raw)},timeout=5.0,follow_redirects=False)
    return res.status_code==200 and len(res.content)<=2048 and res.json()=={"status":"CONSUMED","trial":TRIAL_ID,"request_id":d["request_id"]}
async def review(council):
    events=[];guards=[]
    lt=council.ledger.set(events);et=council.effort_overrides.set({});pt=council.MAGI_PUBLIC.set(False);at=council.audition_mode.set(False);gt=council.gatekeeper.EVENTS.set(guards)
    try:
        council.gatekeeper_guard("request",text=QUESTION)
        payload,err=council.build_payload(QUESTION,"review")
        if err or not isinstance(payload,dict) or payload.get("tools"):return 423,{"status":"PAYLOAD_HOLD","api_attempts":{},"api_events":[]}
        payload["generationConfig"]["maxOutputTokens"]=512
        try:r=await asyncio.wait_for(council.call_model(MODEL,payload,"review",no_retry=True,model_key="stable",strict_output_limit=True),timeout=10)
        except Exception:r={}
        counts=dict(Counter(e.get("stage","unknown") for e in events))
        evidence=[{k:e.get(k) for k in ("stage","model","outcome","http_status") if k in e} for e in events]
        good=(len(events)==1 and events[0].get("stage")=="stable" and events[0].get("model")==MODEL and events[0].get("outcome")=="http_ok" and isinstance(r,dict) and r.get("finish_reason")=="STOP" and not r.get("error") and isinstance(r.get("answer"),str) and bool(r["answer"].strip()))
        if not good:return 502,{"status":"UNVERIFIED","api_attempts":counts,"api_events":evidence}
        return 200,{"status":"OK","answer":r["answer"],"model":MODEL,"api_attempts":counts,"api_events":evidence}
    except Exception:
        return 502,{"status":"UNVERIFIED","api_attempts":dict(Counter(e.get("stage","unknown") for e in events)),"api_events":[{k:e.get(k) for k in ("stage","model","outcome","http_status") if k in e} for e in events]}
    finally:
        council.ledger.reset(lt);council.effort_overrides.reset(et);council.MAGI_PUBLIC.reset(pt);council.audition_mode.reset(at);council.gatekeeper.EVENTS.reset(gt)

def mount_trial(council,existing_app,*,config=None,consume_fn=consume,review_fn=review):
    if config is None:
        try:until=int(os.getenv("NAVI_CHAT_TRIAL_UNTIL","0"))
        except ValueError:until=0
        config={"enabled":os.getenv("NAVI_CHAT_TRIAL_ENABLED")=="true","key":os.getenv("NAVI_CHAT_TRIAL_KEY",""),"service_token":os.getenv("NAVI_CHAT_SITE_SERVICE_TOKEN",""),"until":until,"site_origin":os.getenv("NAVI_CHAT_SITE_ORIGIN","")}
    active=0;done=asyncio.Event();done.set()
    async def app(scope,receive,send):
        nonlocal active
        if scope.get("type")!="http":return await existing_app(scope,receive,send)
        path=scope.get("path")
        if path!=PATH:
            # Do not alter existing routes or auth. The one short trial is exclusive
            # with actual Council HTTP requests; health does not dispatch any model.
            if path=="/health":return await existing_app(scope,receive,send)
            await done.wait()
            active+=1
            try:return await existing_app(scope,receive,send)
            finally:active-=1
        async def reply(code,obj):
            await send({"type":"http.response.start","status":code,"headers":[(b"content-type",b"application/json"),(b"cache-control",b"no-store")]})
            await send({"type":"http.response.body","body":json.dumps(obj,ensure_ascii=False).encode()})
        def failure(status):return {"status":status,"api_attempts":{},"api_events":[]}
        if not available(config):return await reply(423,failure("HOLD"))
        if scope.get("method")!="POST" or scope.get("query_string",b""):return await reply(400,failure("INVALID"))
        sigs=[v for k,v in scope.get("headers",[]) if k.lower()==b"x-navi-trial-signature"]
        if len(sigs)!=1:return await reply(401,failure("UNAUTHORIZED"))
        raw=bytearray()
        while True:
            m=await receive()
            if m.get("type")!="http.request":return
            raw.extend(m.get("body",b""))
            if len(raw)>1024:return await reply(413,failure("TOO_LARGE"))
            if not m.get("more_body",False):break
        try:d=validated(bytes(raw),sigs[0].decode("ascii"),config)
        except Exception:d=None
        if not d:return await reply(401,failure("UNAUTHORIZED"))
        if active or not done.is_set():return await reply(409,failure("COUNCIL_BUSY"))
        if council.MODEL!=MODEL or not council.MODEL_REGISTRY["stable"][2]:return await reply(423,failure("MODEL_HOLD"))
        # Check current time, idle and single exclusive lease atomically before any await.
        if not available(config):return await reply(423,failure("HOLD"))
        done.clear()
        try:
            try:approved=await asyncio.wait_for(consume_fn(council,config,d),timeout=5.5)
            except Exception:approved=False
            if not approved or not available(config):return await reply(423,failure("ADMISSION_HOLD"))
            code,result=await review_fn(council)
            return await reply(code,result)
        finally:done.set()
    return app
