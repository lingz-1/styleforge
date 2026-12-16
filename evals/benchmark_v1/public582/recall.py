"""Replay the two annotated recall issues with identical tool and closet fixtures."""
from build import read, write, out, content_sha256, _validate_cases

m = read(out/'special.json')
a = read(out/'special_artifacts.json')
assert m['sha256'].startswith('ada51884c08db5a2')
assert m['artifacts_sha256'] == a['sha256'] == content_sha256({k:v for k,v in a.items() if k!='sha256'})
ids = {'SPECIAL-X004', 'SPECIAL-X005'}
m['cases'] = [c for c in m['cases'] if c['case_id'] in ids]
assert len(m['cases']) == 2 and not _validate_cases(m['cases'], a)
m.pop('sha256')
m.update(runtime_version='recall-v1', case_count=len(ids))
m['sha256'] = content_sha256(m)
write('recall.json',m)
write('recall_artifacts.json',a)
print(m['sha256'])

# Keep the follow-up cold-scene diagnosis separate from the paired run.
m.pop('sha256')
m.update(runtime_version='recall-cold-v2',case_count=1,cases=[c for c in m['cases'] if c['case_id']=='SPECIAL-X004'])
m['sha256']=content_sha256(m)
write('cold.json',m)
write('cold_artifacts.json',a)
print(m['sha256'])
