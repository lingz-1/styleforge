"""Inspect actual prompt cards and final selections independently of numeric grades."""
from build import read, out
from evals.benchmark_v1.pilot.oracle_grader import grade_execution
from evals.benchmark_v1.pilot.blind_judge import build_blind_judge_input
from evals.benchmark_v1.pilot.judge_evidence import PROFILE, project

old = read(out/'events.json')
m = read(out/'eventfix.json')
a = read(out/'eventfix_artifacts.json')
assert m['artifacts_sha256']==old['artifacts_sha256']==a['sha256']
folders = [out/(manifest['sha256'][:16]+'-fashionclip-v1') for manifest in (old,m)]
items = {v['item_id']:v['item_type'] for v in a['closet_snapshots'][0]['items']}
assert len(items)==582
lines = ['# 活动搭配复测', '',
    '沿用原六条提问、582 件衣橱与活动和天气快照。原版 E002 使用已存档的重试结果。新版盲评增加活动资料，原版与新版分数不作直接对比。', '',
    '下表按实际生成提示词和交付的单品 ID 去重统计。颜色按视觉主色统计，不代表材质或精确色值。', '',
    '|用例|版本|可见总数|可见银色|可见粉色|交付套数|含银色套数|含粉色套数|含帽子套数|',
    '|---|---|---|---|---|---|---|---|---|']
for prev,c in zip(old['cases'],m['cases'],strict=True):
    k=c['case_id']
    assert prev['conversation']==c['conversation'] and prev['scenario']==c['scenario']
    for name,d in zip(['原版','复测'], folders):
        if not (d/(k+'.json')).exists():
            continue
        x = read(d/(k+'.json'))['results'][0]
        if x['execution_status']!='completed':
            print(k, name, x['execution_status'])
            continue
        payload=x['turns'][-1]['assistant_payload']
        cards={i for b in payload['agentic_outcome']['batch_generation_contexts'] for i in b['prompt_card_ids']}
        outfits=[set(r['item_ids']) for r in payload['result'].get('recommendations',[])]
        silver,pink=({uid for uid,v in x['visual_evidence'].items() if v['primary_color']==col} for col in ['silver','pink'])
        hats={uid for uid,t in items.items() if t=='hats'}
        counts=[sum(bool(o & group) for o in outfits) for group in (silver,pink,hats)]
        lines.append(f'|{k}|{name}|{len(cards)}|{len(cards&silver)}|{len(cards&pink)}|{len(outfits)}|'+ '|'.join(map(str,counts))+'|')
        packet=project(build_blind_judge_input(c,a,x),PROFILE)
        assert any(f['kind']=='event_source' for f in packet['frozen_evidence']['external_facts'])
        if c['case_id']=='EVENT-E003':
            grade=grade_execution(c,a,x)
            violations=[r for r in grade['assertions'] if r.get('reason')=='unavailable_item_used']
            print(name,k,violations)
            if name=='原版':
                assert violations and grade['strict_task_success'] is False
print('\n'.join(lines))
if (folders[1]/f'eventfix_shared_{PROFILE}_grades.json').exists():
    (folders[1]/'audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
