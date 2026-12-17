import test from 'node:test'
import assert from 'node:assert/strict'
import { apiHeaders } from '../src/services/auth.js'
import mini from '../../miniprogram/utils/auth.js'
import request from '../../miniprogram/utils/request.js'
import images from '../../miniprogram/utils/image.js'

test('Web sends credentials only to local or secure same-origin API routes', () => {
  const origin = 'https://example.org'
  assert.deepEqual(apiHeaders('/api/health', '', origin), {})
  assert.deepEqual(apiHeaders('/api/images/x', 'test', origin), { Authorization: 'Bearer test' })
  for (const path of ['//elsewhere.example/api/x', '/api/../outside', 'https://evil.test/api/']) {
    assert.throws(() => apiHeaders(path, 'test', origin))
  }
  assert.throws(() => apiHeaders('/api/x', 'test', 'http://example.org'))
})

test('mini program never adds credentials to external downloads', () => {
  const session = { baseUrl: 'https://example.org', token: 'test' }
  assert.deepEqual(mini.apiHeaders('https://example.org/images/x', session), { Authorization: 'Bearer test' })
  assert.deepEqual(mini.apiHeaders('https://example.org.evil.test/images/x', session), {})
  session.baseUrl = 'http://example.org'
  assert.throws(() => mini.apiHeaders('http://example.org/x', session))
})

test('mini requests and cached images follow the current session', async t => {
  const session = { baseUrl: 'https://example.org', token: 'first', generation: 0 }
  const url = session.baseUrl + '/items/1/image'
  const headers = []
  globalThis.getApp = () => ({ globalData: session })
  globalThis.wx = {
    request({ header, success }) {
      success({ statusCode: 200, data: header.Authorization })
    },
    downloadFile({ header, success }) {
      headers.push(header.Authorization)
      success({ statusCode: 200, tempFilePath: 'local-' + headers.length })
    },
  }
  t.after(() => {
    delete globalThis.getApp
    delete globalThis.wx
  })
  assert.equal(await request.get('/health'), 'Bearer first')
  assert.equal(await images.downloadImage(url), 'local-1')
  assert.equal(await images.downloadImage(url), 'local-1')
  session.token = 'second'
  session.generation++
  assert.equal(await images.downloadImage(url), 'local-2')
  assert.deepEqual(headers, ['Bearer first', 'Bearer second'])
})
