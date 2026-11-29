<script setup lang="ts">
import { onMounted, ref } from 'vue'

const host = ref<HTMLElement | null>(null)

const attrs: Record<string, string> = {
  'data-repo': 'ZangXuanyi/fai-for-dbd-md',
  'data-repo-id': 'R_kgDOV_6Ztg',
  'data-category': 'Announcements',
  'data-category-id': 'DIC_kwDOV_6Zts4DMOB5',
  'data-mapping': 'pathname',
  'data-strict': '0',
  'data-reactions-enabled': '1',
  'data-emit-metadata': '0',
  'data-input-position': 'top',
  'data-theme': 'preferred_color_scheme',
  'data-lang': 'zh-CN',
  'data-loading': 'lazy',
}

onMounted(() => {
  if (!host.value || host.value.querySelector('script')) return

  const script = document.createElement('script')
  script.src = 'https://giscus.app/client.js'
  script.async = true
  script.crossOrigin = 'anonymous'
  for (const [key, value] of Object.entries(attrs)) {
    script.setAttribute(key, value)
  }
  host.value.appendChild(script)
})
</script>

<template>
  <section id="comments" class="fai-comments">
    <p class="fai-comments__title" role="heading" aria-level="2">评论</p>
    <p class="fai-comments__hint">
      评论基于 GitHub Discussions，需要登录 GitHub 账号；也可以在
      <a href="https://github.com/ZangXuanyi/fai-for-dbd-md/discussions" target="_blank" rel="noreferrer">仓库讨论区</a>
      直接发起话题。
    </p>
    <div ref="host" class="fai-comments__host" />
  </section>
</template>
