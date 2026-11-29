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
      {
        text: '正文',
        items: [
          { text: '代前言：人工智能的历史与现状', link: '/history' },
          {
            text: '第 1 章 线性层',
            collapsed: false,
            items: [
              { text: '本章导读', link: '/linear/' },
              { text: '1.1 机器学习究竟做了个什么事情', link: '/linear/01-ml-basics' },
              { text: '1.2 简单的分类问题', link: '/linear/02-classification' },
              { text: '1.3 简单的回归问题', link: '/linear/03-regression' },
              { text: '1.4 复杂的非线性问题与多层神经网络', link: '/linear/04-nonlinear' },
              { text: '1.5 从理论到实践：怎样训练一个模型', link: '/linear/05-training' },
              { text: '1.6 使用 PyTorch 的实操', link: '/linear/06-pytorch' },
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
        ],
      },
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
              { text: '1.1 机器学习究竟做了个什么事情', link: '/linear/01-ml-basics' },
              { text: '1.2 简单的分类问题', link: '/linear/02-classification' },
              { text: '1.3 简单的回归问题', link: '/linear/03-regression' },
              { text: '1.4 复杂的非线性问题与多层神经网络', link: '/linear/04-nonlinear' },
              { text: '1.5 从理论到实践：怎样训练一个模型', link: '/linear/05-training' },
              { text: '1.6 使用 PyTorch 的实操', link: '/linear/06-pytorch' },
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
