function apiHeaders(url, session = getApp().globalData) {
  const { token, baseUrl } = session
  if (!token || !url.startsWith(baseUrl + '/')) return {}
  if (!/^https:\/\/[a-z0-9.-]+(:\d+)?$/i.test(baseUrl) &&
      !/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(baseUrl)) {
    throw new Error('令牌仅可用于 HTTPS 或本机 API')
  }
  return { Authorization: 'Bearer ' + token }
}

module.exports = { apiHeaders }
