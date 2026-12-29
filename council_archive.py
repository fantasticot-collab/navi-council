"""Private archive export for a trusted host. No MCP route or network access."""
import json
import re
from council_jobs import digest, TTL, _ID


def snapshot(jobs, key):
    """Export only a completed, unexpired public result for the current owner."""
    if not re.fullmatch(_ID, key):
        raise ValueError("invalid id")
    with jobs.db() as db:
        row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (key, jobs.owner)).fetchone()
        now = jobs.clock()
        if (not row or jobs.stopped() or row["state"] != "result_available"
                or not row["result"] or not now < row["purge"] <= now + TTL):
            raise ValueError("not available")
        raw = row["result"]
        if len(raw.encode()) > 4_000_000 or not isinstance(json.loads(raw), dict):
            raise ValueError("invalid result")
        return dict(version=1, key=key, owner=jobs.owner, request=row["fingerprint"],
                    deadline=row["deadline"], purge_ms=int(row["purge"]*1000),
                    digest=digest(raw), raw=raw)
