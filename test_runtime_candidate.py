"""Run with synthetic env values only; no network requests are allowed."""
import asyncio,httpx,server,council_lab_app
from council_adapters import make_review
from machine_receiver import QUESTION
async def main():
 calls=[]
 async def fake(req):
  calls.append(req.url.path)
  assert req.url.host=='generativelanguage.googleapis.com'
  assert req.url.path.endswith('/gemini-3.5-flash-lite:generateContent')
  return httpx.Response(200,json={'candidates':[{'content':{'parts':[{'text':'30 minutes'}]},'finishReason':'STOP'}]})
 async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as client:
  server.http_client=client
  result=await make_review(server)(QUESTION,{})
  assert result['status']=='OK' and len(calls)==1
  server.http_client=None
 async with httpx.AsyncClient(transport=httpx.ASGITransport(app=council_lab_app.app),base_url='http://test') as cli:
  for path,code in [('/health',200),('/mcp',401),('/oauth/google/start',403),('/lab/scheduler-review',403)]:
   resp=await cli.post(path);assert resp.status_code==code
 print('actual server import, mocked provider POST, 4 route controls: PASS')
if __name__=='__main__':asyncio.run(main())
