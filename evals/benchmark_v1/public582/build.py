"""Build a separate evaluation with a shared public wardrobe."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root), str(root/'apps/api')]
from evals.benchmark_v1.pilot import run_pilot as pilot  # noqa: E402
from evals.benchmark_v1.fact_binder import FactBinder  # noqa: E402
from evals.benchmark_v1._canonical import content_sha256  # noqa: E402
from evals.benchmark_v1.formal_natural_v3.build_natural_formal import (  # noqa: E402
    _execution_state,
    _validate_cases,
)
from evals.public_wardrobe import load_public_manifest, validate_visual_coverage  # noqa: E402

base = Path(__file__).resolve().parent.parent/'formal_natural_v3'
out = root/'artifacts/evaluation/public582_v1'
vision = root/'artifacts/evaluation/public/public_wardrobe_vision.json'
hybrid = root/'artifacts/evaluation/v3/p_outfit_vision_attributes_hybrid570.json'
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def write(name, data):
    out.mkdir(exist_ok=True)
    (out/name).write_text(json.dumps(data, ensure_ascii=False, indent=2),encoding='utf8')

def audit():
    p = load_public_manifest()
    cache = pilot.load_visual_attribute_cache(vision)
    validate_visual_coverage(p, cache)
    ids = {i['dataset_item_id'] for i in p['items']}
    other = set(pilot.load_visual_attribute_cache(hybrid))
    assert len(ids)==len(p['items'])==582
    invalid = [i['key'] for i in p['items'] if hashlib.sha256(
        (Path(p['image_root'])/i['relative_image_path']).read_bytes()).hexdigest()!=i['image_sha256']]
    assert not invalid, invalid
    report = dict(images_verified=len(ids), public_visual=len(ids & cache.keys()),
                  other_visual=len(other), shared=len(ids & other),vision_sha256=content_sha256(cache))
    print(report,flush=True)
    write('audit.json',report)

anchors = {
    'white_shirt': (111152399,'白色短款衬衫'), 'black_trousers': (157629068,'黑色紧身裤'),
    'black_stilettos': (196144884,'黑色细高跟鞋'), 'tote': (91693625,'拼色托特包'),
    'knit_top': (159507199,'米色针织衫'), 'white_sneakers': (147174559,'白色高帮运动鞋'),
    'raincoat': (127561957,'绿色波点连帽夹克'), 'lace_dress': (169728320,'蓝白扎染连衣裙'),
    'nude_pumps': (193817407,'黑色尖头平底鞋'), 'black_blazer': (144790462,'黑色皮质西装外套'),
    'clutch': (164429335,'红色手拿包'), 'sport_tee': (108777963,'浅蓝色短袖T恤'),
    'sport_shorts': (104173171,'红色运动短裤'), 'sport_trainers': (134642365,'黑白运动鞋'),
    'sport_cap': (158352197,'粉色棒球帽'), 'silk_blouse': (111247374,'奶油色无袖衬衫'),
    'midi_skirt': (121298164,'灰色中长裙'), 'black_loafers': (192166799,'黑色乐福鞋'),
    'trench': (103770666,'黑色风衣'), 'soft_cardigan': (165628600,'米色针织开衫'),
    'polyvore_raw_195135398': (105123708,'黑色运动鞋'),
}

def build():
    m = read(base/'natural_formal_manifest.json')
    a = read(base/'natural_formal_artifacts.json')
    binder = FactBinder()
    old = {s['snapshot_id']:s for s in a['closet_snapshots']}
    ev = {e['evidence_bundle_id']:e for e in a['evidence_bundles']}
    snapshots, evidence, lanes = {}, {}, {}
    names = {i['item_key']:i['name'] for s in old.values() for i in s['items']}
    aliases = {'蓝色速干短袖':'sport_tee','深蓝防雨外套':'raincoat','黑色功能运动鞋':'polyvore_raw_195135398',
               '米色开衫':'soft_cardigan'}
    for n,c in enumerate(m['cases']):
        env = c['environment']
        prior = old[env['closet_snapshot_id']]['fixture_name']
        fixture = prior if prior in ('limited','real_sparse') else 'real_public'
        lanes[c['case_id']] = 'boundary' if fixture == prior else 'shared'
        external = [f['payload'] for f in ev[env['evidence_bundle_id']]['facts'] if f['kind']=='external_fact']
        if fixture != prior:
            raw = json.dumps(c,ensure_ascii=False).replace('wardrobe_snapshot:'+prior,'wardrobe_snapshot:'+fixture)
            inp = c['execution_input']
            for key in [*inp['current_item_keys'],inp['anchor_item_key']]:
                if not key:
                    continue
                number,label = anchors[key]
                raw = raw.replace('"'+key+'"','"polyvore_raw_'+str(number)+'"')
                raw = raw.replace(names[key],label)
                for alias,source in aliases.items():
                    if source == key:
                        raw = raw.replace(alias,label)
            c = m['cases'][n] = json.loads(raw)
        bound = binder.bind(fixture,c['scenario']['fact_references'],external_facts=external)
        s,e = bound.closet_snapshot,bound.evidence_bundle
        snapshots[s['snapshot_id']] = s
        evidence[e['evidence_bundle_id']] = e
        c['environment'].update(closet_snapshot_id=s['snapshot_id'],closet_snapshot_sha256=s['sha256'],
            evidence_bundle_id=e['evidence_bundle_id'],evidence_bundle_sha256=e['sha256'])
        keys = set(i['item_key'] for i in s['items'])
        inp = c['execution_input']
        assert set(inp['current_item_keys']) <= keys and (not inp['anchor_item_key'] or inp['anchor_item_key'] in keys)
    a.update(closet_snapshots=list(snapshots.values()),evidence_bundles=list(evidence.values()))
    a['execution_states'] = {c['case_id']:_execution_state(c,a) for c in m['cases']}
    errors = _validate_cases(m['cases'],a)
    if errors:
        raise ValueError((len(errors),errors[:2]))
    a.pop('sha256')
    a['sha256'] = content_sha256(a)
    m.pop('sha256')
    m.update(artifacts=str((out/'artifacts.json').relative_to(root).as_posix()),artifacts_sha256=a['sha256'],
             source=str((base/'natural_formal_manifest.json').relative_to(root).as_posix()),
             status='program_validated_awaiting_human_review')
    m['sha256'] = content_sha256(m)
    write('manifest.json',m)
    write('artifacts.json',a)
    write('lanes.json',lanes)
    print(len(lanes),list(lanes.values()).count('shared'),m['sha256'])

if __name__ == '__main__':
    audit()
    build()
    print({k:v for k,v in pilot.preflight().items() if isinstance(v,bool)})
