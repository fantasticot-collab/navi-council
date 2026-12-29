import {test} from 'node:test'
import assert from 'node:assert/strict'
import {DatabaseSync} from 'node:sqlite'
import {spawnSync} from 'node:child_process'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {privateArchive} from './council_archive.mjs'

const program=`
import asyncio,sys,json
from council_jobs import Jobs
from council_archive import snapshot
async def main():
    j=Jobs(sys.argv[1],"fixture",lambda:1000)
    key="TEST_ARCHIVE_20261229"
    command="[STABLE] Public sample"
    j.provision(key,command,1100,1)
    async def runner(_):
        return {"answer":"大阪🌸"*45000,"api_attempts":{},"api_events":[]}
    j.handle("[JOB_SUBMIT] "+key+" "+command,runner)
    await asyncio.gather(*j.tasks)
    print(json.dumps(snapshot(j,key),ensure_ascii=False))
asyncio.run(main())`

function open(file){
  const db=new DatabaseSync(file)
  const storage={
    sql:{exec:(q,...args)=>db.prepare(q).all(...args.map(x=>x instanceof ArrayBuffer?new Uint8Array(x):x))},
    transactionSync(fn){
      db.exec('BEGIN IMMEDIATE')
      try{const r=fn();db.exec('COMMIT');return r}
      catch(e){db.exec('ROLLBACK');throw e}
    }
  }
  return {db,storage}
}
if(process.argv[2]==='read'){
  const {db,storage}=open(process.argv[3])
  const b=JSON.parse(process.argv[4])
  const result=await privateArchive(storage,()=>b,()=>1001000).read(b.key)
  db.close()
  process.stdout.write(JSON.stringify({status:result.status,digest:result.digest,answer:result.raw&&JSON.parse(result.raw).answer.length}))
}else{
 const dir=mkdtempSync(join(tmpdir(),'navi-archive-'))
 const file=join(dir,'source')
 const run=spawnSync('python3',['-c',program,file],{encoding:'utf8',maxBuffer:2000000})
 assert.equal(run.status,0,run.stderr)
 const packet=JSON.parse(run.stdout)
 rmSync(file)
 const {key,owner,request,deadline,digest}=packet
 for(const mode of ['restore','stop','late','wrong-owner','wrong-job','duplicate','expiry','tamper','missing','rollback','revoke','bad-hash','recheck-stop','clock-error']){
  test(mode,async t=>{
    const dest=join(dir,mode)
    const {db,storage}=open(dest)
    t.after(()=>db.close())
    const binding={key,owner,request,deadline,publicOnly:true,stopped:false}
    let now=1000000
    const a=privateArchive(storage,()=>binding,()=>now)
    if(mode==='stop')binding.stopped=true
    if(mode==='late')now=packet.purge_ms
    if(mode==='wrong-owner')binding.owner='a'.repeat(64)
    if(mode==='wrong-job')binding.request='b'.repeat(64)
    if(mode==='rollback')db.exec("CREATE TRIGGER x BEFORE INSERT ON navi_parts_v1 WHEN NEW.n=1 BEGIN SELECT RAISE(ABORT,'fault'); END")
    const result=await a.save(mode==='bad-hash'?{...packet,raw:'bad'}:packet)
    if(['stop','late','wrong-owner','wrong-job','rollback','bad-hash'].includes(mode)){
      assert.equal(result.status,'HOLD')
      for(const table of ['navi_parts_v1','navi_archive_v1'])
        assert.equal(db.prepare('SELECT count(*) n FROM '+table).get().n,0)
      return
    }
    assert.equal(result.status,'STORED')
    if(mode==='recheck-stop'){
      const pending=a.read(key)
      binding.stopped=true
      assert.equal((await pending).status,'HOLD')
      return
    }
    if(mode==='clock-error'){
      now=NaN
      assert.equal((await a.read(key)).status,'HOLD')
      return
    }
    if(mode==='restore'){
      const child=spawnSync(process.execPath,[process.argv[1],'read',dest,JSON.stringify(binding)],{encoding:'utf8'})
      assert.equal(child.status,0,child.stderr)
      assert.deepEqual(JSON.parse(child.stdout),{status:'MATCH',digest,answer:180000})
      return
    }
    if(mode==='duplicate'){
      assert.equal((await a.save(packet)).status,'ALREADY_STORED')
      assert.equal((await a.save({...packet,purge_ms:packet.purge_ms-1})).status,'HOLD')
      assert.equal((await a.read(key)).raw,packet.raw)
      return
    }
    if(mode==='expiry'){now=packet.purge_ms;assert.equal(a.purge(),1)}
    if(mode==='tamper')db.exec('UPDATE navi_parts_v1 SET data=zeroblob(42) WHERE n=1')
    if(mode==='missing')db.exec('DELETE FROM navi_parts_v1 WHERE n=2')
    if(mode==='revoke'){a.revoke(key);assert.equal((await a.save(packet)).status,'HOLD')}
    assert.equal((await a.read(key)).status,'HOLD')
  })
 }
 test.after(()=>rmSync(dir,{recursive:true,force:true}))
}
