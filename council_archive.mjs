// Private SQLite Durable Object helper. No fetch handler or public RPC.
// Trusted host provides binding from its own reservation, never from the message.
const hex = /^[a-f0-9]{64}$/
const encoder = new TextEncoder()
const decoder = new TextDecoder('utf-8', {fatal:true})
const chunkSize = 128 * 1024
const hold = () => ({status:'HOLD', resend:false, executionPermission:false})
async function sha(bytes) {
  const result = await crypto.subtle.digest('SHA-256', bytes)
  return Array.from(new Uint8Array(result), x=>x.toString(16).padStart(2,'0')).join('')
}
function bound(b, r, now) {
  return Number.isSafeInteger(now) && now>0 && r && r.version===1 && b.publicOnly===true && b.stopped===false &&
    /^[A-Za-z0-9_-]{16,64}$/.test(b.key) && b.key===r.key &&
    hex.test(b.owner) && b.owner===r.owner && hex.test(b.request) && b.request===r.request &&
    Number.isSafeInteger(b.deadline) && b.deadline===r.deadline &&
    Number.isSafeInteger(r.purge_ms) && r.purge_ms>now && r.purge_ms<=now+3600000 &&
    r.purge_ms-3600000 < b.deadline*1000 && hex.test(r.digest)
}

export function privateArchive(storage, lookup, clock=Date.now) {
  const query = (q,...args) => [...storage.sql.exec(q,...args)]
  const atomic = f => storage.transactionSync(f)
  atomic(()=>{
    query('CREATE TABLE IF NOT EXISTS navi_archive_v1(key TEXT PRIMARY KEY, owner TEXT, request TEXT, deadline INTEGER, purge_ms INTEGER, digest TEXT, parts INTEGER, revoked INTEGER)')
    query('CREATE TABLE IF NOT EXISTS navi_parts_v1(key TEXT, n INTEGER, data BLOB, PRIMARY KEY(key,n))')
    query('CREATE INDEX IF NOT EXISTS navi_purge_v1 ON navi_archive_v1(purge_ms)')
  })
  const head = key => query('SELECT 1 AS version,* FROM navi_archive_v1 WHERE key=?',key)[0]
  function check(key,r,now) {
    const b=lookup(key)
    if(!b || b.key!==key || !bound(b,r,now) || r.revoked) throw Error('closed')
  }
  function revoke(key) {
    query('DELETE FROM navi_parts_v1 WHERE key=?',key)
    query('UPDATE navi_archive_v1 SET revoked=1 WHERE key=?',key)
  }
  // Caller must latch the reservation STOP in lookup as well, even before first save.
  function purge() {
    return atomic(()=>{
      const expired=query('SELECT key FROM navi_archive_v1 WHERE purge_ms<=? AND revoked=0 LIMIT 16',clock())
      for(const r of expired) revoke(r.key)
      return expired.length
    })
  }
  async function save(packet) {
    try {
      const {key,owner,request,deadline,purge_ms,digest,raw,version}=packet
      if(typeof raw!=='string'||!raw||raw.length>4000000) return hold()
      const bytes=encoder.encode(raw)
      if(bytes.length>4000000 || await sha(bytes)!==digest) return hold()
      const r={key,owner,request,deadline,purge_ms,digest,version}
      return atomic(()=>{
        check(key,r,clock())
        const prior=head(key)
        if(prior) {
          check(key,prior,clock())
          if(prior.digest!==digest || prior.purge_ms!==purge_ms) return hold()
          return {status:'ALREADY_STORED',digest}
        }
        const parts=Math.ceil(bytes.length/chunkSize)
        query('INSERT INTO navi_archive_v1 VALUES(?,?,?,?,?,?,?,0)',key,owner,request,deadline,purge_ms,digest,parts)
        for(let n=0;n<parts;n++)
          query('INSERT INTO navi_parts_v1 VALUES(?,?,?)',key,n,bytes.slice(n*chunkSize,(n+1)*chunkSize).buffer)
        check(key,r,clock())
        return {status:'STORED',digest}
      })
    } catch {return hold()}
  }
  async function read(key) {
    try {
      const {r,bytes}=atomic(()=>{
        const r=head(key)
        check(key,r,clock())
        if(!Number.isInteger(r.parts)||r.parts<1||r.parts>31) throw Error('size')
        const data=query('SELECT n,data FROM navi_parts_v1 WHERE key=? ORDER BY n',key)
        if(data.length!==r.parts) throw Error('missing')
        const bytes=new Uint8Array(4000000)
        let pos=0
        for(const [n,d] of data.entries()){
          if(d.n!==n||d.data.byteLength>chunkSize) throw Error('part')
          bytes.set(new Uint8Array(d.data),pos)
          pos+=d.data.byteLength
        }
        return {r,bytes:bytes.slice(0,pos)}
      })
      if(await sha(bytes)!==r.digest) return hold()
      return atomic(()=>{
        const latest=head(key)
        check(key,latest,clock())
        if(latest.digest!==r.digest) return hold()
        return {status:'MATCH',raw:decoder.decode(bytes),digest:r.digest,resend:false,executionPermission:false}
      })
    } catch {return hold()}
  }
  return {save,read,purge,revoke:key=>atomic(()=>revoke(key))}
}
