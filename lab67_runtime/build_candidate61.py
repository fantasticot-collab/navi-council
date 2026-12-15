"""Local-only builder. No deploy, OAuth, secret reads or network in builder.
Build a time-bounded candidate after separate execution authorization. Runtime
requires the four explicitly provisioned service-local environment variables.
"""
import hashlib, json, pathlib, re, sys, time
ROOT=pathlib.Path(__file__).resolve().parent
DISABLED_SHA='50666868cc9a40b464f7207701b943412db1f8d57c7baad6b2204ea3a95aa258'
ORIGINAL_BLOB='94e51c4a7b0a36b6707ccc1058c4c720548fa746'
ANCHOR='    return M0bRuntime(enabled=False)'
FLAGS=('scope_approved','identity_approved','revoke_approved','personal_project_verified','execution_approved')

def build(source,plan,now=None):
    if hashlib.sha256(source).hexdigest()!=DISABLED_SHA: raise ValueError('LAB60 source mismatch')
    if set(plan)!=set(FLAGS)|{'attempt','start_utc','end_utc','client_id_sha256'} or not all(plan[f] is True for f in FLAGS): raise ValueError('Explicit verified plan required')
    attempt=plan['attempt']; start=plan['start_utc']; end=plan['end_utc']; fingerprint=plan['client_id_sha256']
    if not isinstance(attempt,str) or not re.fullmatch(r'[A-Za-z0-9_-]{12,64}',attempt): raise ValueError('Invalid attempt')
    if type(start) is not int or type(end) is not int or not 0<end-start<=600: raise ValueError('Invalid window')
    now=time.time() if now is None else now
    if not now<=start<=now+600 or end-now>1200: raise ValueError('Window must start shortly after generation')
    if not isinstance(fingerprint,str) or not re.fullmatch(r'[0-9a-f]{64}',fingerprint): raise ValueError('Invalid fingerprint')
    # Literal values below are non-secret, fixed per explicitly approved attempt.
    # A project attestation is NOT established by a fingerprint alone.
    body=f'''    # LAB61: activation is limited to this exact, separately approved attempt.
    if not {start!r} <= time.time() < {end!r}:
        return M0bRuntime(enabled=False)
    client_id = os.environ.get('M0B_CLIENT_ID', '')
    if (not re.fullmatch(r'[A-Za-z0-9_-]+\\.apps\\.googleusercontent\\.com', client_id)
            or not hmac.compare_digest(hashlib.sha256(client_id.encode('ascii')).hexdigest(), {fingerprint!r})):
        return M0bRuntime(enabled=False)
    return M0bRuntime(enabled=True, scope_approved=True, identity_approved=True,
        revoke_approved=True, personal_project_verified=True, attempt={attempt!r},
        start_utc={start!r}, end_utc={end!r}, client_id=client_id,
        secret=os.environ.get('M0B_CLIENT_SECRET', ''),
        owner_email=os.environ.get('M0B_OWNER_EMAIL', ''),
        ticket=os.environ.get('M0B_OPERATOR_TICKET', ''))'''
    text=source.decode('utf-8')
    if text.count(ANCHOR)!=1: raise ValueError('Anchor mismatch')
    candidate=text.replace(ANCHOR,body)
    if candidate.replace(body,ANCHOR)!=text: raise ValueError('Inverse patch mismatch')
    compile(candidate,'candidate61.py','exec')
    return candidate.encode('utf-8')

if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('Usage: python build_candidate61.py approved-plan.json output.py')
    plan=json.loads(pathlib.Path(sys.argv[1]).read_text())
    result=build((ROOT/'server_disabled.py').read_bytes(),plan)
    pathlib.Path(sys.argv[2]).write_bytes(result)
    print('Full candidate syntax PASS; no deployment or OAuth performed.')
