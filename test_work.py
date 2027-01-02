from test_council_520 import s,asyncio,httpx,json,unittest,patch
import time
class Work(unittest.IsolatedAsyncioTestCase):
 async def asyncSetUp(self):
    self.sent=[]
    self.failure=None
    self.until=int(time.time()+300)
    s.review_stats.clear()
    self.reset()
    async def send(req):
        self.sent.append(req)
        if len(self.sent)==1 and self.failure:
            if self.failure=='refused':raise httpx.ConnectError('x') from ConnectionRefusedError()
            if isinstance(self.failure,int):return httpx.Response(self.failure)
            raise self.failure('example')
        return httpx.Response(200,json={'choices':[{'message':{'content':'ok'},'finish_reason':'stop'}],
            'candidates':[{'content':{'parts':[{'text':'ok'}]}}]})
    s.http_client=httpx.AsyncClient(transport=httpx.MockTransport(send))
 def reset(self):
    self.sent.clear()
    s.health_observations.clear()
    s.review_stats.clear()
    for v in s.health.values():v.update(failures=0,until=0)
 async def asyncTearDown(self):await s.http_client.aclose()
 async def runjob(self,mode='2',spec='nvidia=medium,nvidia_vl=low,groq_high=medium',hist='',body='explain rain'):
    return await s.consult_gemini(f'[WORK{mode}_PUBLIC:{spec}][UNTIL:{self.until}]'+hist+' '+body)
 async def test_switch(self):
    for f in (httpx.ConnectTimeout,httpx.PoolTimeout,'refused'):
        self.reset()
        self.failure=f
        r=await self.runjob()
        self.assertEqual(r['api_attempts'],{'nvidia':1,'groq_high':1},r)
        self.assertEqual(r['answer'],'ok')
        self.assertEqual(len(self.sent),2)
        self.assertEqual(len({e['review_metric']['uid'] for e in r['api_events']}),2)
 async def test_one(self):
    self.failure=httpx.ConnectTimeout
    self.assertEqual((await self.runjob(''))['api_attempts'],{'nvidia':1})
 async def test_no_switch(self):
    for f in (401,403,429,500,502,503,504,httpx.ReadTimeout,httpx.WriteTimeout,httpx.ConnectError,httpx.RemoteProtocolError):
        self.reset()
        self.failure=f
        r=await self.runjob()
        self.assertEqual(len(self.sent),1,r)
        self.assertIn('error',r)
 async def test_same_provider(self):
    self.failure=httpx.PoolTimeout
    r=await self.runjob(spec='nvidia=medium,nvidia_vl=low')
    self.assertEqual(len(self.sent),1)
 async def test_short(self):
    self.until=int(time.time()+24)
    self.assertEqual((await self.runjob())['selected'],'groq_high')
 async def test_deadline(self):
    for left in (-3,1,620):
        self.until=int(time.time()+left)
        self.assertIn('error',await self.runjob())
    self.assertFalse(self.sent)
 async def test_invalid(self):
    for spec in ('stable=LOW','nvidia=low,stable=LOW','nvidia=medium,v4=HIGH','stable=LOW,stable=HIGH'):
        self.assertIn('error',await self.runjob(spec=spec))
    for h in ('[HIST:nvidia=1/2/3]','[HIST:other=1/1/1]','[HIST:nvidia=3/2/1,nvidia=2/1/1]'):
        self.assertIn('error',await self.runjob(hist=h))
    self.assertIn('error',await self.runjob(body='[MAGI] test'))
    self.assertFalse(self.sent)
 async def test_ready(self):
    s.observe_health('groq_high','ready','review')
    self.assertEqual((await self.runjob())['selected'],'groq_high')
 async def test_history(self):
    r=await self.runjob(hist='[HIST:nvidia=7/1/2300,groq_high=8/8/1250]')
    self.assertEqual(r['selected'],'groq_high')
    self.assertNotIn('HIST',self.sent[0].content.decode())
    self.assertNotIn('rain',str(r['api_events']))
 async def test_stable(self):
    self.failure=httpx.ConnectTimeout
    r=await self.runjob(spec='stable=LOW,groq_high=medium')
    self.assertEqual(r['api_attempts'],{'stable':1,'groq_high':1})
 async def test_cooldown(self):
    for key in s.RESELECT_KEYS:s.observe_health(key,'service_error','review',cooldown=60)
    self.assertIn('error',await self.runjob())
    self.assertFalse(self.sent)
 async def test_cap(self):
    async def fail(req):
        self.sent.append(req)
        raise httpx.PoolTimeout('x')
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        with patch.object(s,'http_client',client):
            r=await self.runjob(spec='stable=LOW,groq_high=low,nvidia=medium')
            self.assertEqual(len(self.sent),2,r)
 async def test_restart_history(self):
    from council_history import history
    records=[]
    for _ in range(6):
        r=await self.runjob(spec='groq_high=low,nvidia=none')
        records.append(r['api_events'][0]['review_metric'])
    self.reset()
    s.review_stats.clear()
    now=int(time.time())
    choices={'nvidia':'none','groq_high':'low'}
    data=history(records+records,choices,now)
    self.assertIn('groq_high=6/6/',data)
    self.assertEqual(history(records,choices,now+86401*7),'')
    self.assertEqual(history(records,{'groq_high':'medium'},now),'')
    with self.assertRaises(ValueError):history(records+[dict(records[0],ms=22222)],choices,now)
    self.assertEqual((await self.runjob(spec='nvidia=none,groq_high=low',hist=data))['selected'],'groq_high')
