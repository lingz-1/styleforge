"""Use identical cases, artifacts and judge settings for the diversity run."""
from build import read, write, out, content_sha256, _validate_cases

m = read(out/'eventfix.json')
a = read(out/'eventfix_artifacts.json')
assert m['artifacts_sha256'] == a['sha256']
assert len(m['cases']) == 6 and not _validate_cases(m['cases'], a)
m.pop('sha256')
m['runtime_version'] = 'slot-attribute-mmr-v2'
m['sha256'] = content_sha256(m)
write('slate.json', m)
write('slate_artifacts.json', a)
print(m['sha256'])
