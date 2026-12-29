"""One-shot public jobs. Private local DB, one instance, never auto-resume."""
import asyncio
import contextvars
import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

_ACTIVE = contextvars.ContextVar("council_job", default=None)
_ID = r"[A-Za-z0-9_-]{16,64}"
_SINGLE = r"\[(?:STABLE|GROQ_HIGH|NVIDIA|NVIDIA_VL)\]"
_SEELE = "[SEELE_PUBLIC][SEELE]"
PAGE = 3000
TTL = 3600


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def capacity(command):
    match = re.fullmatch(r"(" + _SINGLE + r"|\[SEELE_PUBLIC\]\[SEELE\])\s*(.+)", command, re.S)
    if not match or len(command) > 12000:
        raise ValueError("unsupported command")
    route, body = match.groups()
    if not body.strip() or body.strip().startswith("["):
        raise ValueError("nested command")
    if route == _SEELE and len(body.strip()) > 3000:
        raise ValueError("topic too long")
    return 14 if route == _SEELE else 1


def before_post(name):
    """Called after normal guard checks, before counters or provider I/O."""
    active = _ACTIVE.get()
    if active:
        store, key = active
        store.debit(key, name)


class Jobs:
    def __init__(self, path, owner, clock=time.time):
        self.path = Path(path) if path else None
        self.owner = digest(owner)
        self.clock = clock
        self.tasks = set()

    @contextmanager
    def db(self, create=False):
        path = self.path
        if not path or not path.is_absolute() or path.is_symlink():
            raise ValueError("private absolute path required")
        if path.parent.stat().st_mode & 0o077:
            raise ValueError("use a private directory")
        if create:
            path.touch(mode=0o600, exist_ok=True)
        if not path.is_file() or path.stat().st_mode & 0o077:
            raise ValueError("unavailable")
        conn = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=0.25)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def provision(self, key, command, deadline, limit):
        """Offline only. Caller supplies a previously authorized budget reservation ID."""
        now = int(self.clock())
        if (not re.fullmatch(_ID, key) or capacity(command) != limit
                or type(limit) is not int or type(deadline) is not int
                or not now < deadline <= now + 3600):
            raise ValueError("invalid reservation")
        with self.db(create=True) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs(
                id TEXT PRIMARY KEY, owner TEXT, fingerprint TEXT, deadline INTEGER,
                cap INTEGER, state TEXT, attempts TEXT, result TEXT, purge INTEGER)""")
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,'reserved','[]',NULL,NULL)",
                       (key, self.owner, digest(command), deadline, limit))

    def stopped(self):
        try:
            self.path.with_name(self.path.name + ".stop").lstat()
        except FileNotFoundError:
            return False
        return True

    def debit(self, key, name):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (key,self.owner)).fetchone()
            if not row or row["state"] != "running" or self.stopped() or self.clock() >= row["deadline"]:
                raise ValueError("closed")
            attempts = json.loads(row["attempts"])
            # Each fixed SEELE seat can make one post per round.
            per_model = 2 if row["cap"] == 14 else 1
            if len(attempts) >= row["cap"] or attempts.count(name) >= per_model:
                raise ValueError("exhausted")
            if name not in attempts and len(set(attempts)) >= 7:
                raise ValueError("changed panel")
            db.execute("UPDATE jobs SET attempts=? WHERE id=?", (json.dumps(attempts+[name]),key))

    def handle(self, text, runner):
        if not self.path:
            return {"status":"disabled"}
        match = re.fullmatch(r"\[JOB_(SUBMIT|STATUS|RESULT|STOP)\] ("+_ID+r")(?: (.+))?",text,re.S)
        if not match:
            return {"status":"invalid"}
        op,key,tail = match.groups()
        if op == "RESULT":
            if not re.fullmatch(r"[0-9]{1,8}",tail or "0"):
                return {"status":"invalid"}
        elif (op=="SUBMIT") != bool(tail):
            return {"status":"invalid"}
        try:
            return self._handle(op,key,tail,runner)
        except (OSError,sqlite3.Error,ValueError,TypeError,RuntimeError):
            return {"status":"hold","resend":False}

    def _handle(self, op, key, tail, runner):
        with self.db() as db:
            now = self.clock()
            db.execute("UPDATE jobs SET state='expired',result=NULL WHERE purge<=? AND result IS NOT NULL",(now,))
            db.execute("UPDATE jobs SET state='unknown' WHERE state='running' AND deadline<=?",(now,))
            row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (key,self.owner)).fetchone()
            if row is None:
                return {"status":"not_found","resend":False}
            state = row["state"]
            if state == "reserved" and row["deadline"] <= now:
                db.execute("UPDATE jobs SET state='expired' WHERE id=?", (key,))
                state = "expired"
            info = dict(job_id=key,status=state,resend=False,deadline=row["deadline"],
                        reserved_posts=json.loads(row["attempts"]))
            if op=="STOP" and state in ("reserved","running"):
                db.execute("UPDATE jobs SET state='stopped' WHERE id=?",(key,))
                return {**info,"status":"stopped","in_flight_not_revoked":True}
            if op=="RESULT" and row["result"] is not None:
                offset = int(tail or "0")
                raw = row["result"]
                if offset>=len(raw):
                    return {"status":"invalid_offset"}
                return {**info,"chunk":raw[offset:offset+PAGE],"digest":digest(raw),
                        "next_offset":offset+PAGE if offset+PAGE<len(raw) else None}
            if op!="SUBMIT":
                return info
            if digest(tail)!=row["fingerprint"] or capacity(tail)!=row["cap"]:
                return {"status":"conflict","resend":False}
            if state!="reserved":
                return info
            if now>=row["deadline"] or self.stopped() or db.execute(
                    "SELECT 1 FROM jobs WHERE state='running'").fetchone():
                return {**info,"status":"hold"}
            db.execute("UPDATE jobs SET state='running' WHERE id=?",(key,))
        # No creation on status/read, and no retry even if the process dies here.
        task = asyncio.create_task(self.run(key,tail,row["deadline"],runner),
                                   context=contextvars.Context())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {**info,"status":"accepted"}

    async def run(self, key, command, deadline, runner):
        _ACTIVE.set((self,key))
        raw = None
        state = "unknown"
        try:
            with self.db() as db:
                row = db.execute("SELECT state FROM jobs WHERE id=? AND owner=?", (key,self.owner)).fetchone()
                if not row or row["state"] != "running" or self.stopped() or self.clock() >= deadline:
                    raise ValueError("closed")
            async with asyncio.timeout(max(0,deadline-self.clock())):
                result = await runner(command)
                raw = json.dumps(result,ensure_ascii=False,allow_nan=False)
                if len(raw.encode())>4_000_000:
                    raise ValueError("oversize")
                state = "result_available"
        except (Exception,asyncio.CancelledError):
            raw = None
        try:
            with self.db() as db:
                now = self.clock()
                if self.stopped() or now>=deadline:
                    state,raw = "unknown",None
                db.execute("""UPDATE jobs SET state=?,result=?,purge=?
                    WHERE id=? AND owner=? AND state='running'""",
                    (state,raw,now+TTL,key,self.owner))
        except (OSError,sqlite3.Error,ValueError):
            pass  # Committed running marker blocks retransmission until expiry and beyond.


def in_job():
    return _ACTIVE.get() is not None
