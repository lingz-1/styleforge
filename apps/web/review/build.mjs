import { build } from 'vite'
import vue from '@vitejs/plugin-vue'
import { readFileSync, writeFileSync, existsSync, copyFileSync } from 'node:fs'
import { resolve, sep } from 'node:path'
import { homedir } from 'node:os'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const repo = resolve(root, '../..')
const shared = process.argv[2] === '--public582'
const dir = resolve(repo, shared ? 'artifacts/evaluation/public582_v1' : 'artifacts/evaluation/benchmark_integrity/human_v3')
const read = path => JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
const stem = shared && ['smoke','development','special','feedback','recheck','events','recall','cold','eventfix','slate','weather','regression78','primary36','overlap18'].includes(process.argv[3]) ? process.argv[3]+'_fashionclip' : 'primary'
const input = read(resolve(dir, stem+'.json'))
const {role, version, rows} = input
const pack = shared ? input : {role, version, rows: rows.map(({id,task,history,context,turns,facts}) =>
  ({id,task,history,selected:context.initial_selected_item_ids,turns,items:facts.wardrobe_items}))}
const draft = shared ? resolve(dir,role+'_draft.json') : process.argv[2] || resolve(homedir(), 'Downloads/primary_draft.json')
const seed = !pack.calibration && existsSync(draft) ? read(draft) : {role, version, answers:{}}
if (seed.role !== role || seed.version !== version) throw Error('Draft version mismatch')
const snapshots = read(shared ? resolve(dir,'artifacts.json') : resolve(repo,'evals/benchmark_v1/formal_natural_v3/natural_formal_artifacts.json')).closet_snapshots
const paths = new Map(snapshots.flatMap(s=>s.items.map(i=>[i.item_id,i.relative_image_path])))
const photos = {}
const images = resolve(process.env.STYLEFORGE_IMAGES || 'E:/01-style-dataset/p-outfit/images')
const ids = new Set(pack.rows.flatMap(r=>(r.items || pack.closets[r.closet]).map(i=>i.item_id)))
for (const id of ids) {
  const path = paths.get(id)
  if (!path) continue
  const file = resolve(images,path)
  if (!file.startsWith(images+sep) || !/\.jpg$/i.test(file)) throw Error(path)
  photos[id] = 'data:image/jpeg;base64,' + readFileSync(file).toString('base64')
}
const result = await build({
  root, configFile:false, plugins:[vue()],
  define:{'process.env.NODE_ENV':'"production"'},
  build:{write:false,cssCodeSplit:false,lib:{entry:resolve(root,'review/main.js'),name:'StyleReview',formats:['iife']}}
})
const output = [result].flat()[0].output
const css = output.find(a=>a.fileName.endsWith('.css')).source
const js = output.find(a=>a.type==='chunk').code
const data = JSON.stringify({pack,photos,seed:seed.answers}).replaceAll('<','\\u003c')
const html = `<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="connect-src 'none'; img-src data: blob:">
<title>StyleForge · 穿搭体验评估</title><style>${css}</style>
<body><div id="app"></div><script>window.reviewData=${data}</script>
<script>${js.replace(/<\/script/gi,'<\\/script')}</script></body></html>`
const primary = resolve(dir,stem+'.html')
const backup = resolve(dir,stem+'_full.html')
if (existsSync(primary) && !existsSync(backup)) copyFileSync(primary,backup)
writeFileSync(primary,html)
console.log({cases:rows.length, photos:Object.keys(photos).length, items:ids.size})
