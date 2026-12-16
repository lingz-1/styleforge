"""Audit the recorded retrieval separately from recommendation quality."""
from build import read, out
from evals.benchmark_v1.pilot.judge_evidence import PROFILE

manifest = read(out/'special.json')
folder = out/(manifest['sha256'][:16]+'-fashionclip-v1')
run = read(folder/f'special_shared_{PROFILE}_execution.json')
assert run['manifest_sha256'] == manifest['sha256']
rows = {x['case_id']:x for x in run['results']}
assert len(rows) == len(manifest['cases']) == 24
lines = ['# 特殊场景与日期核查', '',
         '基准时间为上海 2026-12-15 09:00。模型实际执行，天气和活动均由固定测试环境返回。检索命中只核对请求及返回状态，不代表最终搭配采用了证据。', '',
         '|编号|用户输入|目的地和日期|天气返回|活动查询与返回|交付|',
         '|---|---|---|---|---|---|']
for case in manifest['cases']:
    key = case['case_id']
    row = rows[key]
    ctx = case['scenario']['context']
    city, day = ctx['location']['city'], ctx['event_datetime'][:10]
    goal = case['oracle']['context_grounding']
    answer = row['turns'][-1]['assistant_payload']
    g = answer['agentic_outcome']['grounding_context']
    ok = (g['destination_city'],g['explicit_date']) == (city,day)
    obs = row['context_observations']
    w = [v for v in obs if v['tool']=='weather']
    e = [v for v in obs if v['tool']=='event_search']
    weather = goal['weather_expectation']
    event = goal['event_search_expectation']
    if not w or any((v['city'],v['date'],v['status']) != (city,day,weather) for v in w):
        weather = '异常'
    name = ctx['activity']['name']
    if '《' in name:
        name = name[name.index('《'):name.index('》')+1]
    if bool(e) != (event!='not_required') or any(v['status']!=event or
            not all(t in v['query'] for t in (city,day,name)) for v in e):
        event = '异常'
    query = ' / '.join(v['query'] for v in e)
    message = case['conversation']['initial_user_message']
    place = city+' '+day if ok else '异常'
    lines.append(f"|{key}|{message}|{place}|{weather}|{query} {event}|{answer['status']}|")
path = folder/'context.md'
path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(path, 'mismatches', sum('异常' in s for s in lines))
