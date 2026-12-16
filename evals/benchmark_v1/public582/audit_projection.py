"""Measure serialized inputs without issuing any provider calls."""
import json
from build import read, write, out
from evals.benchmark_v1.pilot.blind_judge import build_blind_judge_input, blind_input_fingerprint
from evals.benchmark_v1.pilot.judge_evidence import project, PROFILE

art = read(out/'artifacts.json')
rows = []
for scope in ('smoke','development'):
    m = read(out/('manifest.json' if scope=='smoke' else 'development.json'))
    d = out/(m['sha256'][:16]+'-live')
    cases = {c['case_id']:c for c in m['cases']}
    for result in read(d/(scope+'_shared_execution.json'))['results']:
        if result['execution_status']!='completed':
            continue
        key = result['case_id']
        raw = build_blind_judge_input(cases[key],art,result)
        before = json.dumps(raw,sort_keys=True,ensure_ascii=False)
        packet = project(raw,PROFILE)
        after = json.dumps(packet,sort_keys=True,ensure_ascii=False,separators=(',',':'))
        assert raw==json.loads(before)
        assert blind_input_fingerprint(raw)!=blind_input_fingerprint(packet)
        frozen = packet['frozen_evidence']
        ids = {i['item_id'] for i in frozen['wardrobe_items']}
        full = {i['item_id'] for i in raw['frozen_evidence']['wardrobe_items']}
        mentioned = json.dumps({k:v for k,v in raw.items() if k!='frozen_evidence'})
        assert {i for i in full if i in mentioned} <= ids
        inventory = frozen['inventory_scope']
        assert inventory['total']==sum(inventory['item_type_counts'].values())==len(full)==582
        rest = inventory.get('remaining_catalog_name_and_visual_inference',[])
        if rest or raw['task_type'] in ('wardrobe_gap','wardrobe_compatibility'):
            assert len(rest)+len(ids)==582
        row = dict(scope=scope,id=key,detailed=len(ids),brief=len(rest),
                   old_chars=len(before),new_chars=len(after),old_bytes=len(before.encode()),
                   new_bytes=len(after.encode()),reduction=round(100*(1-len(after)/len(before)),2))
        rows.append(row)
        print(scope,key,len(ids),len(rest),len(before),len(after),row['reduction'])
write('projection_audit.json',dict(profile=PROFILE,rows=rows))
