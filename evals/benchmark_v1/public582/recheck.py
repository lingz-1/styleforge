"""Freeze a separate diagnostic cohort without overwriting first attempts."""
from build import out, read, write, content_sha256

m = read(out/'special.json')
a = read(out/'feedback_artifacts.json')
special = read(out/'special_artifacts.json')
ids = {'SPECIAL-X012','SPECIAL-X014','SPECIAL-X017','SPECIAL-X023','FORMAL-R027'}
m['cases'] = [c for c in m['cases'] + read(out/'feedback.json')['cases'] if c['case_id'] in ids]
a['execution_states'] = {k:v for k,v in {**special['execution_states'], **a['execution_states']}.items() if k in ids}
for c in m['cases']:
    key = c['scenario']['context']['context_fixture_id']
    if key in special['context_fixtures']:
        a['context_fixtures'][key] = special['context_fixtures'][key]
a.pop('sha256')
a['sha256'] = content_sha256(a)
m.pop('sha256')
m.update(case_count=len(ids), artifacts_sha256=a['sha256'])
m['sha256'] = content_sha256(m)
write('recheck_artifacts.json',a)
write('recheck.json',m)
print(m['sha256'])
