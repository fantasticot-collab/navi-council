"""Local, deterministic outbound guard for Navi Council. Not a general DLP firewall.
No network, no raw-content logging, no dependency beyond the Python standard library.
"""
from __future__ import annotations
import ipaddress
import re
import unicodedata
from collections import Counter
from contextvars import ContextVar
from urllib.parse import urlsplit, unquote, parse_qsl

VERSION = '0.1.0'
MAX_TEXT = 512_000
MAX_NODES = 12000
MAX_DEPTH = 32
EVENTS = ContextVar('gatekeeper_events', default=None)
COUNTS = Counter()

# These are detection heuristics, not proof that other content is public.
PATTERNS = {
    'private_key': r'-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----',
    'credential_token': r'(?<![A-Za-z0-9])(?:AIza[A-Za-z0-9_-]{30,}|(?:gh[pousr]_|github_pat_|gsk_|nvapi-|sk-(?:proj-|live-|test-)?)[A-Za-z0-9_-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})(?![A-Za-z0-9_-])',
    'credential_assignment': r'(?i)(?<![\w-])(?:api[_ -]?key|client[_ -]?secret|access[_ -]?token|refresh[_ -]?token|password|passwd|secret[_ -]?key|パスワード|秘密鍵|認証トークン)["\']?\s*[:=]\s*["\']?[^\s"\'\]}]{3,}',
    'bearer_token': r'(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}',
    'email': r'(?i)(?<![\w.+-])[A-Z0-9.!#$%&\'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+\b',
    'jp_phone': r'(?<![\d-])(?:0[5789]0[- ]?\d{4}[- ]?\d{4}|0(?:[1-9]\d{0,3})-\d{1,4}-\d{4}|\+81[- ]?(?:\(0\)[- ]?)?[1-9]\d{0,3}[- ]?\d{1,4}[- ]?\d{4})(?!\d)',
    'labeled_personal': r'(?i)(?:氏名|本名|自宅住所|住所|生年月日|マイナンバー|個人番号|口座番号|電話番号|カード番号|full[_ ]?name|home[_ ]?address|date[_ ]?of[_ ]?birth|social[_ ]?security[_ ]?number|bank[_ ]?account[_ ]?number|credit[_ ]?card[_ ]?number)["\']?\s*[:=]\s*["\']?[^\s"\'\]}]{2,}',
    'confidential_marker': r'(?i)(?:社外秘|部外秘|取扱厳秘|strictly confidential|not for external distribution)',
    'auth_subject': r'(?i)\bauth0\|[a-z0-9_-]{8,}',
    'opaque_media': r'(?i)\bdata:(?:image|video|audio|application)/[^\s;,]{1,80};base64,',
}
COMPILED = {k: re.compile(v) for k,v in PATTERNS.items()}
URL_RE = re.compile(r'https?://[^\s<>"\'`\\]+', re.I)
CARD_RE = re.compile(r'(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)')
SECRET_KEYS = {'password','passwd','apikey','clientsecret','accesstoken','refreshtoken','secretkey','authorization','privatekey','パスワード','秘密鍵','認証トークン'}
PERSONAL_KEYS = {'fullname','homeaddress','dateofbirth','socialsecuritynumber','bankaccountnumber','creditcardnumber','氏名','本名','住所','自宅住所','生年月日','マイナンバー','個人番号','口座番号','電話番号','カード番号'}
URL_SECRET_KEYS = {'key','apikey','token','accesstoken','refreshtoken','signature','sig','password','secret','clientsecret','auth','authorization','code','xamzsignature','xamzcredential','xgoogsignature','xgoogcredential','sas','session','sessionid','ticket','jwt'}
PRIVATE_LINK_HOSTS = {'drive.google.com','docs.google.com','chatgpt.com','chat.openai.com','onedrive.live.com','1drv.ms','dropbox.com','www.dropbox.com'}


def normalize(s):
    # Scan normalized copies only. Never rewrite original user/provider payloads.
    s = unicodedata.normalize('NFKC',s)
    return ''.join(c for c in s if unicodedata.category(c) != 'Cf' and c != '\x00')


def keyname(s):
    return re.sub(r'[\s_.-]+','',normalize(s).casefold())


def url_reason(url):
    try:
        u = urlsplit(url.rstrip('.,;:!?)]}。'))
        h = (u.hostname or '').lower().rstrip('.')
        if not h or u.username is not None or u.password is not None:
            return 'private_or_credential_url'
        if h in PRIVATE_LINK_HOSTS or h.endswith('.sharepoint.com'):
            # Public sharing cannot be verified by this local filter.
            return 'unverified_share_url'
        if h=='localhost' or h.endswith(('.localhost','.local','.internal','.lan','.home')):
            return 'private_or_credential_url'
        try:
            if not ipaddress.ip_address(h).is_global:
                return 'private_or_credential_url'
        except ValueError:
            pass
        for part in (u.query,u.fragment):
            if any(keyname(k) in URL_SECRET_KEYS for k,v in parse_qsl(part,keep_blank_values=True,max_num_fields=128)):
                return 'private_or_credential_url'
        return None
    except (ValueError,UnicodeError):
        return 'uninspectable_url'


def luhn(s):
    d=[int(c) for c in s if c.isascii() and c.isdigit()]
    if not 13<=len(d)<=19 or len(set(d))==1:return False
    return sum((v*2-9 if v*2>9 else v*2) if i%2 else v for i,v in enumerate(reversed(d)))%10==0


def text_reasons(text, secrets=()):
    if not isinstance(text,str) or len(text)>MAX_TEXT:
        return ('inspection_limit',)
    variants = {normalize(text)}
    # Common URL escaping is inspected; arbitrary encodings are out of scope.
    variants.add(normalize(unquote(text)))
    reasons=set()
    for s in variants:
        if any(isinstance(x,str) and len(x)>=8 and (x in text or normalize(x) in s) for x in secrets):
            reasons.add('configured_secret')
        for code,regex in COMPILED.items():
            if regex.search(s):reasons.add(code)
        for m in URL_RE.finditer(s):
            reason=url_reason(m.group())
            if reason:reasons.add(reason)
        if any(luhn(m.group()) for m in CARD_RE.finditer(s)):
            reasons.add('possible_payment_card')
    return tuple(sorted(reasons))


def youtube_url(url):
    try:
        u=urlsplit(url)
        return (u.scheme=='https' and u.hostname=='www.youtube.com' and u.netloc=='www.youtube.com'
                and u.path=='/watch' and not u.fragment and re.fullmatch(r'v=[A-Za-z0-9_-]{11}',u.query) is not None)
    except ValueError:return False


def provider_url_allowed(provider,url,specialist=False):
    try:
        if not isinstance(url,str) or any(ord(c)<=32 or ord(c)==127 for c in url):return False
        u=urlsplit(url)
        h=u.hostname
        if u.scheme!='https' or u.netloc!=h or u.query or u.fragment:return False
        p=u.path
        if provider=='gemini':return h=='generativelanguage.googleapis.com' and bool(re.fullmatch(r'/v1beta/models/[A-Za-z0-9._-]+:generateContent',p))
        if provider=='groq':return h=='api.groq.com' and p=='/openai/v1/chat/completions'
        if provider=='cohere':return h in ('api.cohere.com','api.cohere.ai') and p in ('/v2/chat','/v1/check-api-key')
        if provider=='cloudflare':return h=='api.cloudflare.com' and bool(re.fullmatch(r'/client/v4/accounts/[0-9a-fA-F]{32}/ai/run/@cf/meta/llama-3\.3-70b-instruct-fp8-fast',p))
        if provider=='nvidia':
            return (h=='integrate.api.nvidia.com' and p=='/v1/chat/completions') or (specialist and h=='ai.api.nvidia.com' and (p=='/v1/vlm/google/paligemma' or bool(re.fullmatch(r'/v1/retrieval/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/(?:reranking|parse)',p))))
        return False
    except (ValueError,TypeError):return False


def payload_reasons(payload, secrets=(), *, synthetic_media=False):
    reasons=set();stack=[(payload,0)];nodes=0;chars=0
    while stack:
        v,depth=stack.pop();nodes+=1
        if nodes>MAX_NODES or depth>MAX_DEPTH:return tuple(sorted(reasons|{'inspection_limit'}))
        if isinstance(v,str):
            chars+=len(v)
            if chars>MAX_TEXT:return tuple(sorted(reasons|{'inspection_limit'}))
            if v.lower().startswith('data:'):
                if not synthetic_media:reasons.add('opaque_media')
            else:reasons.update(text_reasons(v,secrets))
        elif isinstance(v,dict):
            for k,x in v.items():
                if not isinstance(k,str):return ('uninspectable_payload',)
                kn=keyname(k)
                if kn in SECRET_KEYS and x not in (None,''):reasons.add('credential_field')
                if kn in PERSONAL_KEYS and x not in (None,''):reasons.add('personal_field')
                if kn in ('inlinedata','imagedata','audio','video','files','imageurl','image'):
                    if not synthetic_media:reasons.add('opaque_media')
                    # Synthetic media constructed by server only. No caller flag.
                    if synthetic_media:continue
                if kn=='filedata':
                    if not isinstance(x,dict) or set(x)!={'fileUri'} or not isinstance(x.get('fileUri'),str) or not youtube_url(x['fileUri']):reasons.add('opaque_media')
                stack.append((x,depth+1));stack.append((k,depth+1))
        elif isinstance(v,(list,tuple)):
            stack.extend((x,depth+1) for x in v)
        elif v is None or type(v) in (int,float,bool):pass
        else:reasons.add('uninspectable_payload')
    return tuple(sorted(reasons))


def record_block(stage, reasons, model=None):
    if not reasons:return
    COUNTS['blocked']+=1
    for reason in reasons:COUNTS[reason]+=1
    events=EVENTS.get()
    if events is not None and len(events)<128:
        row={'stage':stage,'decision':'blocked','reasons':list(reasons),'external_post_started':False}
        if model is not None:row['model_key']=model
        events.append(row)


def status():
    return {'version':VERSION,'mode':'enforce','enabled':True,'local_only':True,'payload_scan':'heuristic_text_and_structured_fields','provider_destination_allowlist':True,'raw_content_logged':False,'blocked_requests_are_not_api_attempts':True,'process_local_counts':dict(COUNTS),'persistent':False,'user_prompt_bypass':False,'approval_bypass_supported':False,'opaque_user_media':'blocked','youtube_native':'allowed_normalized_url_only_content_unverified','coverage':'Council provider POSTs and video route before retrieval; not all ChatGPT or connector traffic','limitations':'Cannot reliably identify arbitrary names, unlabelled addresses, disguised or encoded secrets, confidential meaning, or public status. Passing is not proof of public content.'}


def self_test():
    cases=[('public_math','37×19を計算する',False),('email','連絡先: test@example.invalid',True),('phone','電話 090-0000-0000',True),('secret_assignment','password=synthetic_demo_only',True),('signed_url','https://example.invalid/?token=synthetic',True),('public_url','https://example.org/weather',False),('private_url','https://127.0.0.1/',True)]
    out=[{'case':name,'passed':bool(text_reasons(s))==expected} for name,s,expected in cases]
    return {'mode':'gatekeeper_test','status':'ok' if all(x['passed'] for x in out) else 'failed','tests':out,'passed':sum(x['passed'] for x in out),'total':len(out),'external_api_calls':0}
