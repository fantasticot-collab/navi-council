"""Offline only. Run in a fresh Python process with synthetic credentials."""
import asyncio, os, json, unittest
from unittest.mock import patch
import httpx
os.environ.update(GEMINI_API_KEY='dummy',OAUTH_ISSUER='https://example.invalid',
 OAUTH_AUDIENCE='https://navi-council.onrender.com/mcp',ALLOWED_USER_ID='test',
 NVIDIA_API_KEY='dummy',NVIDIA_ENABLED='true',NVIDIA_VL_ENABLED='true',
 GROQ_API_KEY='dummy',GROQ_HIGH_ENABLED='true')
import server as s

ROUTE='[FAILOVER_PUBLIC:nvidia=high,nvidia_vl=low,groq_high=medium,stable=LOW] explain rain'
class Test(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
    self.posts=[]
    self.kind=200
    s.review_stats.clear()
    s.health_observations.clear()
    for v in s.health.values(): v.update(failures=0,until=0)
    async def respond(req):
        self.posts.append((json.loads(req.content),req.extensions['timeout']['read']))
        if self.kind=='delay':await asyncio.sleep(1)
        if self.kind=='read':raise httpx.ReadTimeout('test')
        if self.kind=='connect':raise httpx.ConnectError('test')
        if self.kind=='bad':return httpx.Response(200,json={})
        return httpx.Response(self.kind,json={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
            'candidates':[{'content':{'parts':[{'text':'ok'}]}}]})
    s.http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
 async def asyncTearDown(self):
    await s.http_client.aclose()
 async def test_depth(self):
    for name, values in [('nvidia',[('none',30),('medium',60),('high',120)]),('nvidia_vl',[('none',30),('low',60),('high',120)])]:
        for level, limit in values:
            with self.subTest(name=name,level=level):
                r=await s.consult_gemini(f'[EFFORT:{name}={level}][{name.upper()}] explain rain')
                self.assertEqual(r.get('answer'),'ok',r)
                self.assertEqual(self.posts[-1][1],limit)
                self.assertEqual(r['api_attempts'],{name:1})
                self.assertEqual(r['api_events'][0]['effort'],level)
    self.assertEqual(len(s.review_stats),6)
 async def test_pinned(self):
    self.kind=503
    r=await s.consult_gemini('[NVIDIA] explain rain')
    self.assertEqual(r['api_attempts'],{'nvidia':1})
 async def test_invalid(self):
    for x in ['nvidia=low,stable=LOW','v4=HIGH,nvidia=high','nvidia=high,nvidia=medium','stable=LOW','nvidia=high,cloudflare=default']:
        r=await s.consult_gemini(f'[FAILOVER_PUBLIC:{x}] test')
        self.assertIn('error',r)
    for x in ['[MAGI] topic','[HEALTH]','[SEELE] topic','']:
        self.assertIn('error',await s.consult_gemini('[FAILOVER_PUBLIC:nvidia=high,stable=LOW] '+x))
    self.assertFalse(self.posts)
 async def test_no_replay(self):
    for k in [401,403,429,502,503,504,'read','connect','bad']:
        s.health_observations.clear()
        self.kind=k
        n=len(self.posts)
        r=await s.consult_gemini(ROUTE)
        self.assertEqual(len(self.posts),n+1)
        self.assertFalse(r['retry_allowed'])
        self.assertIn('error',r)
 async def test_skip(self):
    for name in s.RESELECT_KEYS:
        r=await s.consult_gemini(ROUTE)
        self.assertEqual(r.get('selected'),name,r)
        self.assertEqual(r['api_attempts'],{name:1})
        s.observe_health(name,'rate_limited','review',cooldown=60)
    self.assertEqual((await s.consult_gemini(ROUTE))['api_attempts'],{})
    self.assertEqual(len(self.posts),4)
 async def test_timeout(self):
    self.kind='delay'
    with patch.object(s,'review_seconds',return_value=.02):
        r=await s.consult_gemini(ROUTE)
    self.assertIn('timeout',r['error'])
    self.assertEqual(s.review_stats['nvidia:high']['timeouts'],1)
    self.assertEqual(len(self.posts),1)
    self.kind=200
    self.assertEqual((await s.consult_gemini(ROUTE))['selected'],'nvidia_vl')
 async def test_guard(self):
    with patch.object(s.gatekeeper,'payload_reasons',return_value=['private']):
        self.assertIn('blocked',(await s.consult_gemini(ROUTE))['error'])
    self.assertFalse(self.posts)
 async def test_separate(self):
    self.assertEqual((await s.consult_gemini('[STATUS]'))['version'],'5.1.1')
    self.assertEqual((await s.consult_gemini('[HEALTH]'))['api_attempts'],{})
    self.assertEqual(s.seele_timeout('nvidia'),120)
    self.assertFalse(self.posts)
 async def test_busy(self):
    with patch.object(s.MODEL_REGISTRY['nvidia'][4],'locked',return_value=True):
        self.assertEqual((await s.consult_gemini(ROUTE))['selected'],'nvidia_vl')
 async def test_budget_override(self):
    with patch.dict(os.environ,{'NVIDIA_TIMEOUT':'30'}):
        self.assertLessEqual(s.review_seconds('nvidia','high'),s.NVIDIA_TIMEOUT)
 async def test_parallel(self):
    a,b=await asyncio.gather(s.consult_gemini(ROUTE),s.consult_gemini('[NVIDIA_VL] test'))
    self.assertEqual(a['review_effort'],'high')
    self.assertEqual(b['review_effort'],'none')
    self.assertEqual([len(x['api_events']) for x in (a,b)],[1,1])
 async def test_stable_no_retry(self):
    self.kind=503
    s.observe_health('nvidia','service_error','review',cooldown=10)
    r=await s.consult_gemini('[FAILOVER_PUBLIC:nvidia=none,stable=LOW] test')
    self.assertEqual(r['api_attempts'],{'stable':1})
 async def test_seele_no_fill(self):
    with patch.object(s,'seele_ready',return_value=False):
        r=await s.consult_gemini('[SEELE_PUBLIC][SEELE] public example')
        self.assertEqual(r.get('status'),'needs_preflight',r)
        self.assertFalse(self.posts)
 async def test_magi_no_fill(self):
    r=await s.consult_gemini('[MAGI:nvidia,nvidia,nvidia] public example')
    self.assertIn('error',r)
    self.assertFalse(self.posts)
 async def test_closed(self):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=s.app),base_url='https://example.invalid') as c:
        self.assertEqual((await c.post('/lab/scheduler-review')).status_code,403)
        self.assertEqual((await c.get('/health')).status_code,200)
        self.assertEqual((await c.post('/mcp')).status_code,401)
    self.assertFalse(self.posts)
 async def test_unknown(self):
    r=await s.consult_gemini('plain text')
    self.assertIn('error',r)
    self.assertFalse(self.posts)
 async def test_disabled(self):
    item=list(s.MODEL_REGISTRY['nvidia'])
    item[2]=False
    with patch.dict(s.MODEL_REGISTRY,{'nvidia':tuple(item)}):
        r=await s.consult_gemini(ROUTE)
        self.assertEqual(r['selected'],'nvidia_vl')
        self.assertEqual(len(self.posts),1)
 async def test_default(self):
    for route,limit in [('NVIDIA',60),('NVIDIA_VL',30)]:
        r=await s.consult_gemini('['+route+'] test')
        self.assertEqual(r['review_timeout_seconds'],limit)
if __name__=='__main__':unittest.main()
