App({
  globalData: {
    // Configure an approved HTTPS API origin on physical devices.
    baseUrl: 'http://127.0.0.1:8000',
    token: '',
    generation: 0,
    userId: 'demo-user',
  },

  onLaunch() {
    const saved = wx.getStorageSync('sf_user_id')
    if (saved) {
      this.globalData.userId = saved
    }
  },

  setUserId(id) {
    const value = (id || '').trim()
    if (!value) return
    this.globalData.userId = value
    wx.setStorageSync('sf_user_id', value)
  },
})
