<script setup lang="ts">
withDefaults(
  defineProps<{
    type?: 'theorem' | 'lemma' | 'proposition' | 'corollary' | 'definition' | 'example' | 'remark' | 'proof' | 'intro' | 'note'
    title?: string
    id?: string
  }>(),
  { type: 'note' },
)
</script>

<template>
  <div :id="id" class="fai-box" :class="`fai-box--${type}`">
    <p v-if="title" class="fai-box__title">{{ title }}</p>
    <div class="fai-box__body">
      <slot />
    </div>
  </div>
</template>
