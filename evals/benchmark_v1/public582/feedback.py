"""Isolate three user-reported cases from both the old scores and the new suite."""
from build import out, read, write, content_sha256

m=read(out/'development.json')
a=read(out/'artifacts.json')
ids={'FORMAL-R027','FORMAL-I009','FORMAL-G013'}
m['cases']=[c for c in m['cases'] if c['case_id'] in ids]
a['execution_states']={k:v for k,v in a['execution_states'].items() if k in ids}
for c in m['cases']:
    k=c['case_id']
    state=a['execution_states'][k]['session_context']
    if k=='FORMAL-I009':
        message='周末出去玩想穿得像这条裙子一样，但裙子送洗了，能用别的衣服搭出这种感觉吗？'
        c['conversation']['initial_user_message']=message
        c['user_simulator'].update(user_goal=c['scenario']['goal'],known_facts=[message])
        state['active_task_type']='style_advice'
        state['active_task_state'].update(task_type='style_advice',task_spec={'task_type':'style_advice'},
           constraints=[message],disclosed_facts=[],max_results=1,output_contract=c['output_contract'])
        c['user_simulator']['known_facts']=[message]
    if k=='FORMAL-R027':
        c['conversation']['initial_user_message']='12月23日下午去杭州浙江大学紫金港校区参加毕业答辩，衣服怎么搭？要上台展示，后面还得坐很久。'
        ctx=c['scenario']['context']
        f=read(out/'special_artifacts.json')['context_fixtures']['context-special-x012']
        f.update(case_id=k,fixture_id=ctx['context_fixture_id'])
        f.pop('sha256')
        f['sha256']=content_sha256(f)
        a['context_fixtures'][f['fixture_id']]=f
        ctx.update(reference_datetime=f['reference_datetime'],event_datetime='2026-12-23T14:00:00+08:00',
                   time_expression='12月23日下午',location=f['location'])
        state.update(reference_datetime=ctx['reference_datetime'],event_datetime=ctx['event_datetime'],event_location=ctx['location'])
        state['active_task_state']['original_request']=c['conversation']['initial_user_message']
        c['oracle']['context_grounding'].update(weather_expectation='available',required_behaviors=['uses_available_weather_facts'])
a.pop('sha256')
a['sha256']=content_sha256(a)
m.pop('sha256')
m.update(case_count=3,artifacts_sha256=a['sha256'],oracle_changes={'FORMAL-I009':'reference_only'})
m['sha256']=content_sha256(m)
write('feedback_artifacts.json',a)
write('feedback.json',m)
print(m['sha256'])
