"""Freeze post-audit event checks without rewriting the original suite."""
from build import read, write, out, content_sha256, _validate_cases

m = read(out/'events.json')
a = read(out/'events_artifacts.json')
assert m['artifacts_sha256'] == a['sha256']
m.pop('sha256')
m['runtime_version'] = 'event-guidance-v1'
for c in m['cases']:
    check = next(x for x in c['oracle']['must_not'] if x['code']=='drops_disclosed_constraint')
    check['parameters']['judge_evidence'] = 'event_sources_v1'
    if c['case_id']=='EVENT-E003':
        check['parameters']['unavailable_item_types'] = ['hats']
errors = _validate_cases(m['cases'], a)
if errors:
    raise ValueError(errors[:2])
m['sha256'] = content_sha256(m)
write('eventfix.json',m)
write('eventfix_artifacts.json',a)
print(m['sha256'])
