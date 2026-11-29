import { defineConfig } from 'vitepress'
import { chineseSearchOptimize, pagefindPlugin } from 'vitepress-plugin-pagefind'
import footnote from 'markdown-it-footnote'

const repo = 'https://github.com/ZangXuanyi/fai-for-dbd-md'

export default defineConfig({
  lang: 'zh-CN',
  title: '人工智能基础知识手册',
  description: '从线性层到扩散模型与强化学习：一本讲「为什么」的人工智能基础讲义',
  base: '/fai-for-dbd-md/',

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/fai-for-dbd-md/favicon.svg' }],
    ['meta', { name: 'theme-color', content: '#34557a' }],
  ],

  markdown: {
    math: true,
    image: { lazyLoading: true },
    config(md) {
      md.use(footnote)
    },
  },

  vite: {
    plugins: [
      pagefindPlugin({
        btnPlaceholder: '搜索',
        placeholder: '搜索文档…',
        emptyText: '没有找到相关内容',
        heading: '共 {{searchResult}} 条结果',
        customSearchQuery: chineseSearchOptimize,
        excludeSelector: ['img', 'a.header-anchor', '.fai-comments'],
        filter: item => !item.route.includes('404'),
      }),
    ],
  },

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: '代前言', link: '/history' },
      { text: '第 1 章', link: '/linear/' },
      { text: '第 2 章', link: '/conv/' },
      { text: '第 3 章', link: '/rnn/' },
      { text: '第 4 章', link: '/transformer/' },
      { text: '第 5 章', link: '/gen/' },
      { text: '第 6 章', link: '/rl/' },
      { text: '版权', link: '/licence' },
    ],

    sidebar: [
      {
        text: '正文',
        items: [
          { text: '代前言：人工智能的历史与现状', link: '/history' },
          {
            text: '第 1 章 线性层',
            collapsed: false,
            items: [
              { text: '本章导读', link: '/linear/' },
              { text: '1.1 简单的分类问题', link: '/linear/02-classification' },
              { text: '1.2 简单的回归问题', link: '/linear/03-regression' },
              { text: '1.3 复杂的非线性问题与多层神经网络', link: '/linear/04-nonlinear' },
              { text: '1.4 从理论到实践：怎样训练一个模型', link: '/linear/05-training' },
              { text: '1.5 使用 PyTorch 的实操', link: '/linear/06-pytorch' },
              { text: '参考文献', link: '/linear/references' },
            ],
          },
          {
            text: '第 2 章 卷积神经网络',
            collapsed: false,
            items: [
              { text: '本章导读', link: '/conv/' },
              { text: '2.1 卷积层', link: '/conv/01-conv-layer' },
              { text: '2.2 池化层', link: '/conv/02-pooling' },
              { text: '2.3 上采样层', link: '/conv/03-upsampling' },
              { text: '2.4 典型应用', link: '/conv/04-applications' },
              { text: '参考文献', link: '/conv/references' },
            ],
          },
          {
            text: '第 3 章 递归神经网络',
            collapsed: false,
            items: [
              { text: '本章导读（含 3.1）', link: '/rnn/' },
              { text: '3.2 沿时间反向传播', link: '/rnn/02-bptt' },
              { text: '3.3 门控循环网络', link: '/rnn/03-gated' },
              { text: '3.4 训练与推理的复杂度', link: '/rnn/04-complexity' },
              { text: '3.5 现代循环网络', link: '/rnn/05-modern' },
              { text: '3.6 PyTorch 实践', link: '/rnn/06-practice' },
              { text: '3.7 Seq2Seq 与注意力', link: '/rnn/07-seq2seq' },
              { text: '参考文献', link: '/rnn/references' },
            ],
          },
          {
            text: '第 4 章 Transformer',
            collapsed: false,
            items: [
              { text: '本章导读（含 4.1）', link: '/transformer/' },
              { text: '4.2 多头注意力与 d_k', link: '/transformer/02-multihead' },
              { text: '4.3 Transformer Block', link: '/transformer/03-block' },
              { text: '4.4 位置编码', link: '/transformer/04-position' },
              { text: '4.5 文本的表示', link: '/transformer/05-nlp' },
              { text: '4.6 经典架构：T5/BERT/GPT', link: '/transformer/06-architectures' },
              { text: '4.7 推理与工程优化', link: '/transformer/07-inference' },
              { text: '4.8 现代大语言模型', link: '/transformer/08-llm' },
              { text: '4.9 尚未解决的问题', link: '/transformer/09-open' },
              { text: '参考文献', link: '/transformer/references' },
            ],
          },
          {
            text: '第 5 章 生成模型',
            collapsed: false,
            items: [
              { text: '本章导读', link: '/gen/' },
              { text: '5.2 生成对抗网络', link: '/gen/02-gan' },
              { text: '5.3 自编码器与 VAE', link: '/gen/03-vae' },
              { text: '5.4 扩散模型', link: '/gen/04-diffusion' },
              { text: '5.5 标准化流与流匹配', link: '/gen/05-flows' },
              { text: '5.6 自回归图像生成', link: '/gen/06-ar' },
              { text: '5.7 现代图像生成系统', link: '/gen/07-modern' },
              { text: '5.8 其他应用', link: '/gen/08-apps' },
              { text: '参考文献', link: '/gen/references' },
            ],
          },
          {
            text: '第 6 章 强化学习',
            collapsed: false,
            items: [
              { text: '本章导读', link: '/rl/' },
              { text: '6.2 基于值的方法', link: '/rl/02-value' },
              { text: '6.3 基于策略的方法', link: '/rl/03-policy' },
              { text: '6.4 基于熵的方法', link: '/rl/04-entropy' },
              { text: '6.5 大模型的后训练', link: '/rl/05-post-training' },
              { text: '参考文献', link: '/rl/references' },
            ],
          },
        ],
      },
      {
        text: '关于',
        items: [{ text: '版权与许可', link: '/licence' }],
      },
    ],

    outline: { level: [2, 3], label: '本页目录' },
    docFooter: { prev: '上一篇', next: '下一篇' },
    sidebarMenuLabel: '菜单',
    returnToTopLabel: '回到顶部',
    darkModeSwitchLabel: '外观',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    externalLinkIcon: true,

    editLink: {
      pattern: `${repo}/edit/main/docs/:path`,
      text: '在 GitHub 上编辑此页',
    },

    lastUpdated: { text: '最后更新' },

    socialLinks: [{ icon: 'github', link: repo }],

    footer: {
      message:
        '文字与插图 <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>'
        + ' · 站点代码与插图源文件 <a href="https://www.gnu.org/licenses/agpl-3.0.html" target="_blank" rel="noreferrer">AGPL-3.0</a>',
      copyright: '© 2026 臧炫懿',
    },

    notFound: {
      title: '页面不存在',
      quote: '这一页还没有写，或者已经被移动。',
      linkText: '返回首页',
    },
  },
})
