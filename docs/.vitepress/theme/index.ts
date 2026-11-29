import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import { h } from 'vue'
import Box from './components/Box.vue'
import Giscus from './components/Giscus.vue'
import './styles/custom.css'

export default {
  extends: DefaultTheme,
  Layout() {
    return h(DefaultTheme.Layout, null, {
      'doc-after': () => h(Giscus),
    })
  },
  enhanceApp({ app }) {
    app.component('Box', Box)
  },
} satisfies Theme
