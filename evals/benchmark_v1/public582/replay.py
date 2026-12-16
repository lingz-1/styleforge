"""Generate an offline review pack for a single run, without judge labels."""
import re
from build import read, out, write, content_sha256, sys
from evals.benchmark_v1.pilot.blind_judge import build_blind_judge_input
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

def scrub(x):
    if isinstance(x,list):
        return [scrub(v) for v in x]
    if isinstance(x,dict):
        return {k:scrub(v) for k,v in x.items() if not re.search(
            'judge|critic|trace|diagnostic|agent|review_|score|run_id|image_url|session_id|architecture|latency|tokens|prompt|model_name|_sha256|^_|llm_|schema_version',k,re.I)}
    return x

scope = sys.argv[1] if len(sys.argv)>1 else 'smoke'
if scope == 'regression78':
    from regression78 import dest, paths
    protocol = read(dest/'protocol.json')
    rows, closets = [], {}
    for group, ids in protocol['cases'].items():
        inputs = paths(group)
        manifest = read(inputs['manifest_path'])
        artifacts = read(inputs['artifacts_path'])
        cases = {c['case_id']:c for c in manifest['cases']}
        for key in ids:
            report = read(dest/group/(key+'.json'))
            assert report['manifest_sha256'] == manifest['sha256']
            result, = report['results']
            assert result['case_id'] == key
            case = cases[key]
            snapshot = case['environment']['closet_snapshot_id']
            packet = build_blind_judge_input(case,artifacts,result)
            items = packet['frozen_evidence']['wardrobe_items']
            assert closets.setdefault(snapshot,items) == items
            assert len(items)==582 if protocol['lanes'][key]=='shared' else len(items)<=3
            rows.append(dict(id=key.split('-')[-1],task=case['task_type'],closet=snapshot,
                             history=scrub(packet['prior_business_history']),
                             selected=packet['necessary_context']['initial_selected_item_ids'],
                             turns=scrub(packet['business_turns'])))
    assert len({r['id'] for r in rows}) == len(rows) == 78
    data = dict(rows=rows,closets=closets,role='public582_'+scope)
    data['version'] = content_sha256(data)
    write(scope+'_fashionclip.json',data)
    print(len(rows),len(closets))
    sys.exit(0)
manifest = read(out/('manifest.json' if scope=='smoke' else scope+'.json'))
artifacts = read(out/(scope+'_artifacts.json' if scope in ('special','feedback','recheck','events','recall','cold','eventfix','slate','weather') else 'artifacts.json'))
folder = out/(manifest['sha256'][:16]+'-fashionclip-v1')
cases = {c['case_id']:c for c in manifest['cases']}
rows, closets = [], {}
for lane in (['shared','boundary'] if scope=='development' else ['shared']):
    current = folder/(scope+'_'+lane+'_'+PROFILE+'_execution.json')
    run = read(current)
    assert run['manifest_sha256']==manifest['sha256']
    for result in run['results']:
        if result['execution_status']!='completed':
            continue
        c = cases[result['case_id']]
        snap = c['environment']['closet_snapshot_id']
        packet = build_blind_judge_input(c,artifacts,result)
        items = packet['frozen_evidence']['wardrobe_items']
        assert closets.setdefault(snap,items)==items
        assert len(items)==582 if lane=='shared' else len(items)<=3
        rows.append(dict(id=c['case_id'].split('-')[-1],task=c['task_type'],closet=snap,
                         history=scrub(packet['prior_business_history']),
                         selected=packet['necessary_context']['initial_selected_item_ids'],
                         turns=scrub(packet['business_turns'])))
data = dict(rows=rows,closets=closets,role='public582_'+scope)
data['version'] = content_sha256(data)
write(scope+'_fashionclip.json',data)
print(len(rows),len(closets))
