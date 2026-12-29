"""Isolated candidate. No mount into Council's existing OAuth middleware.
Host must inject real authoritative grant consumption and bounded review;
without those, no call occurs. No user credentials or arbitrary input routes.
"""
import asyncio, hashlib, hmac, json, re, time
QUESTION = "Check this public synthetic example: if 3 independent tasks take 10 minutes each sequentially, calculate total time and explain the assumption."
QUESTION_SHA = hashlib.sha256(QUESTION.encode()).hexdigest()
DOMAIN = b"NAVI-LAB-REVIEW-v1\n"
ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
HEX = re.compile(r"[a-f0-9]{64}\Z")
KEYS = {"version", "grantId", "slot", "fence", "expiresAt", "questionSha"}

class Rejected(Exception): pass

def _unique(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise Rejected("duplicate field")
        out[k]=v
    return out

def verify(body, signature, secret, now):
    if not (isinstance(body,bytes) and 0<len(body)<=2048 and isinstance(signature,str) and HEX.fullmatch(signature) and isinstance(secret,str) and HEX.fullmatch(secret)):
        raise Rejected("invalid envelope")
    expected=hmac.new(secret.encode(),DOMAIN+body,hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected,signature): raise Rejected("signature")
    try: d=json.loads(body.decode("utf-8"),object_pairs_hook=_unique)
    except (ValueError,UnicodeError,TypeError) as e: raise Rejected("JSON") from e
    if not isinstance(d,dict) or set(d)!=KEYS or type(d["version"]) is not int or d["version"]!=1: raise Rejected("schema")
    if not all(isinstance(d[k],str) and ID.fullmatch(d[k]) for k in ("grantId","fence")): raise Rejected("identity")
    if type(d["slot"]) is not int or type(d["expiresAt"]) is not int or d["slot"]!=now//1800000 or not now<d["expiresAt"]<=now+120000: raise Rejected("expired or wrong slot")
    if d["grantId"]!="B-LAB-COUNCIL-01": raise Rejected("wrong grant")
    if d["questionSha"]!=QUESTION_SHA: raise Rejected("task not approved")
    jst_minute=((now//60000)+540)%1440
    if jst_minute+30>720: raise Rejected("outside window")
    return d

async def handle(*, body, signature, secret, enabled, authority, review, clock=lambda:int(time.time()*1000)):
    if enabled is not True or not callable(authority) or not callable(review):
        return 403, {"status":"HOLD"}
    try: grant=verify(body,signature,secret,clock())
    except Rejected: return 403, {"status":"DENIED"}
    # Atomic shared consume must confirm grant/slot/fence/digest, expiry, free quota,
    # budget, no fallback, and authorized fixed route. Never use in-memory replay state.
    try: accepted=await authority(grant)
    except Exception: return 503, {"status":"AUTHORITY_UNKNOWN"}
    if accepted is not True: return 409, {"status":"GRANT_DENIED"}
    # Consumed grants are never reset following uncertain external operation.
    if clock()>=grant["expiresAt"]: return 409, {"status":"EXPIRED_AFTER_CONSUME"}
    try: result=await asyncio.wait_for(review(QUESTION,grant),max(0,(grant["expiresAt"]-clock())/1000))
    except Exception: return 503, {"status":"REVIEW_UNKNOWN"}
    if clock()>=grant["expiresAt"]: return 409, {"status":"EXPIRED_AFTER_REVIEW"}
    if not valid_receipt(result):
        return 502, {"status":"REVIEW_UNVERIFIED"}
    return 200,{"status":"OK","grantId":grant["grantId"],"slot":grant["slot"],"fence":grant["fence"],"text":result["text"],"apiEvents":result["apiEvents"]}


def valid_receipt(result):
    """Match the fixed lab route's single successful provider event."""
    if not isinstance(result, dict) or result.get("status") != "OK":
        return False
    calls, events, text = (result.get(k) for k in ("actualApiCalls", "apiEvents", "text"))
    if type(calls) is not int or calls != 1 or not isinstance(events, list) or len(events) != 1:
        return False
    event = events[0]
    expected = {"stage": "stable", "model": "gemini-3.5-flash-lite",
                "outcome": "http_ok", "http_status": 200, "ok": True}
    if event != expected or event["ok"] is not True or type(event["http_status"]) is not int:
        return False
    try:
        return isinstance(text, str) and bool(text.strip()) and len(text.encode()) <= 48000
    except UnicodeEncodeError:
        return False
