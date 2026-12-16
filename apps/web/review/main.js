import { createApp } from 'vue'
import { ElAlert, ElButton, ElImage, ElCollapse, ElCollapseItem } from 'element-plus'
import 'element-plus/dist/index.css'
import Review from './Review.vue'

const app = createApp(Review)
for (const component of [ElAlert, ElButton, ElImage, ElCollapse, ElCollapseItem]) app.use(component)
app.mount('#app')
