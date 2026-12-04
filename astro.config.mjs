import { defineConfig } from 'astro/config';
import sitemap from '@astrojs/sitemap';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://bowenyu066.github.io',
  redirects: {
    '/blogs/steps-towards-artificial-collective-intelligence/': '/publications/steps-towards-artificial-collective-intelligence/',
  },
  markdown: {
    remarkPlugins: [remarkGfm, remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  integrations: [sitemap()],
});
