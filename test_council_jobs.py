"""Local tests. No credentials or provider network requests."""
import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, AsyncMock
import httpx
import council_jobs as cj

with patch.dict(os.environ, {
    'OAUTH_AUDIENCE':'https://navi-council.onrender.com/mcp',
    'OAUTH_ISSUER':'https://issuer.invalid', 'ALLOWED_USER_ID':'test-user',
    'GEMINI_API_KEY':'offline-test-only','NAVI_JOB_DB':'',
},clear=True):
    import server as s

KEY='test-reservation-01'
CMD='[STABLE] Count the apples.'
TOPIC='[SEELE_PUBLIC][SEELE] How can teams test their work?'
SUB='[JOB_SUBMIT] '+KEY+' '
STATUS='[JOB_STATUS] '+KEY
RESULT='[JOB_RESULT] '+KEY


class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.now=1000
        self.path=Path(root.name)/'db'
        self.j=self.store()
        self.runner=AsyncMock(return_value={'answer':'日'*7000})
        p=patch.object(s,'jobs',self.j)
        p.start()
        self.addCleanup(p.stop)
        net=patch.object(httpx.AsyncClient,'send',side_effect=AssertionError('no network'))
        self.net=net.start()
        self.addCleanup(net.stop)
        client=patch.object(httpx,'AsyncClient',return_value=httpx.AsyncClient(transport=httpx.MockTransport(lambda _: None),trust_env=False))
        client.start()
        self.addCleanup(client.stop)

    def store(self):
        return cj.Jobs(self.path,'test-user',lambda:self.now)

    def prepare(self,cmd=CMD):
        self.j.provision(KEY,cmd,1100,cj.capacity(cmd))

    def call(self,q):
        return self.j.handle(q,self.runner)

    async def wait(self):
        await asyncio.gather(*self.j.tasks)

    def collect(self):
        text=''
        while True:
            page=self.store().handle(RESULT+' '+str(len(text)),None)
            self.assertEqual(page['status'],'result_available')
            text+=page['chunk']
            if page['next_offset'] is None:
                self.assertEqual(cj.digest(text),page['digest'])
                return json.loads(text)
            self.assertEqual(len(text),page['next_offset'])

    async def test_unconfigured(self):
        self.assertEqual(cj.Jobs(None,'x').handle(SUB+CMD,None)['status'],'disabled')
        self.assertEqual(self.call(SUB+CMD)['status'],'hold')
        self.assertFalse(self.path.exists())

    async def test_envelope(self):
        for bad in ('[MAGI] a','[STABLE] [PROBE:v4]','[SEELE_PUBLIC][COMMITTEE] a','[STABLE]  '):
            with self.assertRaises(ValueError):
                cj.capacity(bad)
        with self.assertRaises(ValueError):
            self.j.provision(KEY,TOPIC,1100,12)

    async def test_dedup_paging_and_restart(self):
        self.prepare()
        self.assertEqual(self.call(SUB+CMD)['status'],'accepted')
        self.assertEqual(self.store().handle(SUB+CMD,self.runner)['status'],'running')
        await self.wait()
        self.assertEqual(self.collect(),self.runner.return_value)
        self.assertEqual(self.call(SUB+CMD)['status'],'result_available')
        self.assertEqual(self.call(RESULT+' -1')['status'],'invalid')
        self.runner.assert_awaited_once()

    async def test_wrong_user_and_change(self):
        self.prepare()
        self.assertEqual(cj.Jobs(self.path,'different').handle(STATUS,None)['status'],'not_found')
        self.assertEqual(self.call(SUB+CMD+'!')['status'],'conflict')
        self.runner.assert_not_called()

    async def test_expiration_does_not_rearm(self):
        self.prepare()
        self.call(SUB+CMD)
        await self.wait()
        self.now+=3601
        self.assertEqual(self.call(SUB+CMD)['status'],'expired')
        self.assertNotIn('chunk',self.call(RESULT))

    async def test_interrupted(self):
        self.prepare()
        self.runner.side_effect=RuntimeError('do not replay')
        self.call(SUB+CMD)
        await self.wait()
        self.assertEqual(self.store().handle(SUB+CMD,None)['status'],'unknown')

    async def test_stop(self):
        self.prepare()
        self.call(SUB+CMD)
        self.call('[JOB_STOP] '+KEY)
        await self.wait()
        self.assertEqual(self.call(RESULT)['status'],'stopped')
        self.assertNotIn('chunk',self.call(RESULT))

    async def test_closed_marker(self):
        self.prepare()
        self.path.with_name('db.stop').touch()
        self.assertEqual(self.call(SUB+CMD)['status'],'hold')

    async def test_budget(self):
        self.prepare()
        async def run(_):
            cj.before_post('stable')
            with self.assertRaises(ValueError):
                cj.before_post('stable')
            return {}
        self.j.handle(SUB+CMD,run)
        await self.wait()
        self.assertEqual(self.call(STATUS)['reserved_posts'],['stable'])
        self.assertEqual(self.collect(),{})

    async def test_synchronous_status(self):
        self.assertTrue((await s.consult_gemini('[STATUS]'))['features']['public_jobs']['configured'])
        self.assertEqual((await s.consult_gemini('[HEALTH]'))['api_events'],[])
        self.net.assert_not_called()

    async def test_503_no_retry(self):
        self.prepare()
        self.net.side_effect=None
        self.net.return_value=httpx.Response(503,json={},request=httpx.Request('POST','https://example.invalid'))
        self.assertEqual((await s.consult_gemini(SUB+CMD))['status'],'accepted')
        await self.wait()
        result=self.collect()
        self.net.assert_awaited_once()
        self.assertEqual(result['api_attempts'],{'stable':1})
        self.assertEqual(result['api_events'][0]['http_status'],503)

    async def test_seven_by_two(self):
        self.prepare(TOPIC)
        async def fake(*a,**kw):
            return {'answer':'Independent review. '*12,'finish_reason':'STOP','model':'offline'}
        with patch.object(s,'seele_ready',return_value=True),patch.object(s,'seele_frozen_block',return_value=None), \
             patch.object(s,'call_model',side_effect=fake),patch.object(s,'call_external',side_effect=fake):
            ack=await s.consult_gemini(SUB+TOPIC)
            self.assertEqual(ack['status'],'accepted')
            await self.wait()
        result=self.collect()
        self.assertEqual(result['rounds_completed'],2)
        self.assertEqual([len(r['results']) for r in result['rounds']],[7,7])
        self.assertEqual(result['api_events'],[])
        self.net.assert_not_called()

    async def test_process_reopen(self):
        import subprocess
        import sys
        self.prepare()
        self.call(SUB+CMD)
        await self.wait()
        script = """import sys,json,council_jobs as c
j=c.Jobs(sys.argv[1],'test-user',lambda:1001)
print(json.dumps(j.handle(sys.argv[2],None)))"""
        page=json.loads(subprocess.check_output([sys.executable,'-c',script,str(self.path),RESULT]))
        self.assertEqual(page['chunk'],self.call(RESULT)['chunk'])

    async def test_late_response_suppressed(self):
        self.prepare()
        async def delayed(q):
            self.now=1101
            return {'answer':'late'}
        self.j.handle(SUB+CMD,delayed)
        await self.wait()
        self.assertEqual(self.call(RESULT)['status'],'unknown')
        self.assertNotIn('chunk',self.call(RESULT))

    async def test_concurrent_stores(self):
        self.prepare()
        other='other-reservation-02'
        self.j.provision(other,CMD,1100,1)
        self.call(SUB+CMD)
        self.assertEqual(self.store().handle('[JOB_SUBMIT] '+other+' '+CMD,self.runner)['status'],'hold')
        await self.wait()
        self.runner.assert_awaited_once()

    async def test_stop_before_second_round(self):
        self.prepare(TOPIC)
        async def panel(q):
            for n in range(7):
                cj.before_post(str(n))
            with self.assertRaises(ValueError):
                cj.before_post('replacement')
            self.call('[JOB_STOP] '+KEY)
            with self.assertRaises(ValueError):
                cj.before_post('0')
            return {}
        self.j.handle(SUB+TOPIC,panel)
        await self.wait()
        self.assertEqual(len(self.call(STATUS)['reserved_posts']),7)
        self.assertEqual(self.call(RESULT)['status'],'stopped')
