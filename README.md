# 人工智能基础知识手册（在线版）

《人工智能基础知识手册》的 Markdown 版本，发布在 GitHub Pages：
<https://zangxuanyi.github.io/fai-for-dbd-md/>。

原始 LaTeX 源码在 [ZangXuanyi/fai-for-dbd](https://github.com/ZangXuanyi/fai-for-dbd)。

## 本地开发

```bash
npm install
npm run dev      # http://localhost:5173/fai-for-dbd-md/
npm run build    # 构建到 docs/.vitepress/dist，并生成 Pagefind 搜索索引
npm run preview  # 预览构建产物
```

## 目录结构

```
docs/                  站点内容（Markdown）
  .vitepress/          站点配置与主题
  index.md             首页
  history.md           代前言
  licence.md           版权与许可
.github/workflows/     自动部署到 GitHub Pages
```

## 许可

- 文字与插图：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- 站点代码、插图源文件（`.ts`/`.vue` 等）：[AGPL-3.0](./LICENSE)
- 原始 LaTeX 源码：[LGPL-3.0](https://github.com/ZangXuanyi/fai-for-dbd)

详见 [版权与许可](https://zangxuanyi.github.io/fai-for-dbd-md/licence.html)。
