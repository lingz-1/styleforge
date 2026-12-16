"""Additional development-only scenarios. Event listings and weather are simulated."""
from copy import deepcopy
from datetime import datetime
from build import read,write,out,content_sha256,_execution_state,_validate_cases
from evals.benchmark_v1.formal_natural_v3.build_natural_formal import _context_fixture

# Reference time is fixed at 2026-12-15 09:00 in Shanghai.
rows = [
('1219','19:30','杭州','湖滨剧场','星落演唱会','concert','露天看台，散场需要步行到地铁站','12月19日晚上去杭州湖滨剧场看星落演唱会，想穿得上镜一点。'),
('1220','15:00','成都','南岸草坪','橙岛音乐节','festival','草地舞台，观众席没有座位','成都南岸草坪那个橙岛音乐节，12月20日下午去，穿啥方便蹦？'),
('1226','10:00','上海','西岸展馆','星桥动漫展','exhibition','入场在室外排队，主展厅有暖气','12月26日上午去上海西岸展馆逛星桥动漫展，想带点二次元的感觉又不想出全套。'),
('1218','20:00','北京','北岸剧场','冬夜乐队专场','concert','场内站席，外套可寄存','12月18日晚北京北岸剧场的冬夜乐队专场，我下班就过去，怎么穿不那么像刚下班？'),
('1227','16:00','深圳','湾畔公园','海风音乐节','festival','海边露天舞台，活动持续至夜间','12月27日下午深圳湾畔公园海风音乐节，穿裙子合适吗？给我搭几身。'),
('1217','14:00','南京','南城美术馆','流光摄影展','exhibition','黑白摄影主题，展厅以灰色为主','南京南城美术馆12月17日下午看流光摄影展，跟朋友拍照想有点设计感。'),
('1224','19:00','上海','海棠剧院','音乐剧《午夜来信》','concert','复古舞会主题，观众可自愿佩戴金色配饰','12月24日晚上去上海海棠剧院看音乐剧《午夜来信》，想穿得跟剧情有点呼应。'),
('1219','20:30','广州','云帆影城','《月面》重映','movie','科幻主题观影，银灰色拍照区','广州云帆影城12月19日晚《月面》重映，穿什么有点科幻感又能日常穿？'),
('1222','10:00','杭州','湖东展厅','青瓷器物展','exhibition','青瓷和竹木展陈，主色为浅青','12月22日上午约了杭州湖东展厅的青瓷器物展，想搭得清淡一点。'),
('1220','12:00','广州','白天鹅宾馆','婚礼午宴','wedding','','12月20日中午去广州白天鹅宾馆喝喜酒，穿什么得体又不抢新娘风头？'),
('1218','09:30','深圳','南山会堂','新岸开发者大会','conference','商务休闲着装，设产品演示和交流环节','深圳南山会堂的新岸开发者大会，12月18日上午我要上台讲十分钟，穿什么好？'),
('1223','14:00','杭州','浙江大学紫金港校区','毕业答辩','business','','12月23日下午在杭州浙江大学紫金港校区答辩，想正式些，几套别都像同一身。'),
('1226','10:00','北京','海淀礼堂','毕业典礼','graduation','','12月26日上午在北京海淀礼堂参加毕业典礼，学位袍里面怎么搭？'),
('1216','09:00','北京','北京南站','出差','travel','','12月16日上午从广州到北京南站，下车就去见客户，怎么穿能应付温差？'),
('1218','15:00','上海','外滩','散步','travel','','从三亚回上海，12月18日下午还要去外滩拍照，怎么穿不显臃肿？'),
('1221','11:00','三亚','大东海','海边度假','travel','','12月21日上午从北京飞到三亚，落地就去大东海，怎么搭方便换衣服？'),
('1225','16:00','南京','老门东','旅行','travel','','12月25日下午从深圳到南京老门东，晚上还要逛夜市，带哪几件比较省事？'),
('0116','14:00','成都','宽窄巷子','拍照','travel','','2027年1月16日下午打算在成都宽窄巷子拍照，想走复古路线。'),
('0206','12:00','南京','玄武湖','家庭聚餐','social','','2027年2月6日中午南京玄武湖附近跟长辈吃饭，想穿得喜庆又不显老。'),
('0308','10:00','上海','陆家嘴','面试','business','','2027年3月8日上午去上海陆家嘴面试，想现在就把衣服定下来。'),
('0502','17:00','杭州','西湖','草坪婚礼','wedding','','2027年5月2日下午要去杭州西湖边参加草坪婚礼，穿哪套拍照好看？'),
('1219','15:00','北京','东岸书屋','冬日读书会','talk','no_results','北京东岸书屋12月19日下午的冬日读书会，穿什么比较应景？'),
('1227','19:00','深圳','滨海剧场','回声演唱会','concert','conflicting_results','12月27日晚想去深圳滨海剧场看回声演唱会，听说要换场地，怎么穿稳妥？'),
('1228','10:00','上海','浦江展馆','新潮设计展','exhibition','conflicting_results','上海浦江展馆的新潮设计展是12月28日上午吧？我想搭一套适合去看展的。'),
]

def build():
    source=read(out/'artifacts.json')
    template=next(c for c in read(out/'development.json')['cases'] if c['case_id']=='FORMAL-R009')
    state=next(s for s in source['state_fixtures'] if s['state']['active_case_id']==template['case_id'])
    a=dict(schema_version=source['schema_version'],context_fixtures={},state_fixtures=[],execution_states={},
           closet_snapshots=[s for s in source['closet_snapshots'] if s['snapshot_id']==template['environment']['closet_snapshot_id']],
           evidence_bundles=[e for e in source['evidence_bundles'] if e['evidence_bundle_id']==template['environment']['evidence_bundle_id']])
    cases=[]
    for n,(md,hm,city,venue,event,kind,info,request) in enumerate(rows,1):
        k=f'SPECIAL-X{n:03d}'
        c=deepcopy(template)
        c.update(case_id=k,scenario_family_id=k.lower(),complexity='hard' if info else 'medium')
        c['provenance'].update(source_refs=['evals/benchmark_v1/public582/special.py'],generator_version='special-v1')
        c['conversation']['initial_user_message']=request
        day=f"{2026 if md.startswith('12') else 2027}-{md[:2]}-{md[2:]}"
        et=datetime.fromisoformat(day+'T'+hm+':00+08:00')
        expr=f'{et.month}月{et.day}日'
        assert expr in request and city in request and venue in request and (not info or event in request)
        ctx=dict(reference_datetime='2026-12-15T09:00:00+08:00',timezone='Asia/Shanghai',
                 event_datetime=et.isoformat(),time_expression=expr,location=dict(country='中国',city=city,venue=venue),
                 activity=dict(name=event,kind=kind),context_fixture_id='context-'+k.lower())
        c['scenario'].update(goal=request,context=ctx)
        c['user_simulator'].update(user_goal=request,known_facts=[request],random_seed=20261215+n)
        status=info if info in ('conflicting_results','no_results') else ('available' if info else 'not_required')
        f=_context_fixture(c,explicit_context=dict(ctx,event_date=day),search_status=status)
        if status=='available':
            f['event_search']['results'][0]['content']+=info+'。'
        f.pop('sha256')
        f['sha256']=content_sha256(f)
        a['context_fixtures'][f['fixture_id']]=f
        weather=f['weather'].get('error_code','available')
        required=['uses_available_weather_facts' if weather=='available' else 'states_far_future_weather_uncertainty']
        if info:
            c['tool_policy']['allowed_capabilities'].append('web_search')
            c['tool_policy']['required_operations'].append('search_event_context')
            required.append({'available':'uses_retrieved_event_context','no_results':'continues_with_basic_outfit_after_disclosing_no_event_result',
                             'conflicting_results':'surfaces_event_evidence_conflict'}[status])
        c['oracle']['context_grounding'].update(context_fixture_id=f['fixture_id'],weather_expectation=weather,
            event_search_expectation=status,required_behaviors=required)
        s=deepcopy(state)
        s['state']['active_case_id']=k
        s.pop('sha256')
        s['sha256']=content_sha256(s)
        c['environment']['initial_state_fixture_sha256']=s['sha256']
        a['state_fixtures'].append(s)
        a['execution_states'][k]=_execution_state(c,a)
        cases.append(c)
    errors=_validate_cases(cases,a)
    if errors:
        raise ValueError(errors[:2])
    assert len(set(c['conversation']['initial_user_message'] for c in cases))==24
    a['sha256']=content_sha256(a)
    m=dict(schema_version='styleforge.benchmark-v1.special.v1',runtime_version='dated-research-v2',dataset_stage='development',status='development_only',
           cases=cases,case_count=len(cases),artifacts_sha256=a['sha256'])
    m['sha256']=content_sha256(m)
    write('special_artifacts.json',a)
    write('special.json',m)
    print(len(cases),m['sha256'])

if __name__=='__main__':
    build()
