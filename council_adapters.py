"""Candidate for existing Council. No import of server at import time; injection preserves normal routes."""
import hashlib,hmac,json,re
from machine_receiver import QUESTION
CONSUME_URL="https://navi-scheduler-lab.fantasticot.workers.dev/lab/grant/consume"
DOMAIN=b"NAVI-LAB-CONSUME-v1\n"
HEX=re.compile(r"[a-f0-9]{64}\Z")

def make_authority(client,secret):
    async def authority(grant):
        if not isinstance(secret,str) or not HEX.fullmatch(secret) or client is None:return False
        raw=json.dumps(grant,separators=(",",":"),ensure_ascii=True).encode()
        sig=hmac.new(secret.encode(),DOMAIN+raw,hashlib.sha256).hexdigest()
        response=await client.post(CONSUME_URL,content=raw,headers={"Content-Type":"application/json","X-Navi-Consume-Signature":sig},timeout=10.0,follow_redirects=False)
        if response.status_code!=200:return False
        if len(response.content)>2048:return False
        data=response.json()
        return data=={"status":"CONSUMED","grantId":grant["grantId"],"slot":grant["slot"],"fence":grant["fence"]}
    return authority

def make_review(council):
    async def review(question,grant):
        if question!=QUESTION:return {"status":"DENIED"}
        # Actual source formerly allowed a retry on STABLE. This dedicated path calls
        # the underlying guarded model function with no_retry=True and no fallback.
        if council.MODEL!="gemini-3.5-flash-lite" or not council.MODEL_REGISTRY["stable"][2]:return {"status":"BLOCKED"}
        events=[];guards=[]
        lt=council.ledger.set(events);et=council.effort_overrides.set({});pt=council.MAGI_PUBLIC.set(False);at=council.audition_mode.set(False);gt=council.gatekeeper.EVENTS.set(guards)
        try:
            council.gatekeeper_guard("request",text=question)
            payload,error=council.build_payload(question,"review")
            if error or not isinstance(payload,dict) or payload.get("tools"):return {"status":"BLOCKED"}
            payload["generationConfig"]["maxOutputTokens"]=512
            result=await council.call_model(council.MODEL,payload,"review",no_retry=True,model_key="stable",strict_output_limit=True)
            if not isinstance(result,dict) or result.get("error") or not isinstance(result.get("answer"),str) or not result["answer"].strip() or result.get("finish_reason")!="STOP" or len(events)!=1 or events[0].get("stage")!="stable" or events[0].get("model")!=council.MODEL or events[0].get("outcome")!="http_ok":return {"status":"UNVERIFIED","actualApiCalls":len(events)}
            e=events[0]
            return {"status":"OK","text":result["answer"],"actualApiCalls":1,"apiEvents":[{"stage":"stable","model":e.get("model"),"outcome":"http_ok","http_status":e.get("http_status"),"ok":True}]}
        finally:
            council.ledger.reset(lt);council.effort_overrides.reset(et);council.MAGI_PUBLIC.reset(pt);council.audition_mode.reset(at);council.gatekeeper.EVENTS.reset(gt)
    return review
