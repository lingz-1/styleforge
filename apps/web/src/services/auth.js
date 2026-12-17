const key = 'sf_api_token'

export const getToken = () => sessionStorage.getItem(key) || ''

export function setToken(value) {
  const token = value.trim()
  if (token) sessionStorage.setItem(key, token)
  else sessionStorage.removeItem(key)
  window.location.reload()
}

export function apiHeaders(path, token = getToken(), origin = window.location.origin) {
  if (!token) return {}
  const target = new URL(path, origin)
  if (target.origin !== origin || !target.pathname.startsWith('/api/') ||
      (target.protocol !== 'https:' && !['127.0.0.1', 'localhost', '[::1]'].includes(target.hostname))) {
    throw new Error('令牌仅可用于同源 HTTPS 或本机 API')
  }
  return { Authorization: 'Bearer ' + token }
}

export function apiFetch(path) {
  return fetch(path, { headers: apiHeaders(path), redirect: 'error', cache: 'no-store' })
}
