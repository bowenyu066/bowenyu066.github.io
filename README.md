# Bowen Yu Personal Website

A small Astro static site. Content changes are Markdown-only; design changes live in a few obvious template/CSS files.

## Local development

```bash
npm install
npm run dev
```

Open the URL Astro prints (usually `http://localhost:4321`).

Build and preview the production version:

```bash
npm run build
npm run preview
```

## Folder structure

```text
src/
  content/
    publications/   # one Markdown file per paper
    blogs/          # one Markdown file per blog post
    projects/       # one Markdown file per project
  pages/            # routes
  components/       # PublicationItem, ContentCard, Comments, Icon
  layouts/          # BaseLayout (header, footer, theme toggle)
  styles/site.css   # the entire visual design
public/
  files/cv.pdf      # two-page Academic CV, linked in the nav
  images/           # publication, blog, profile, favicon assets
```

## Add a publication

Create `src/content/publications/<slug>.md`:

```markdown
---
title: "Paper Title"
authors: "First Author, Bowen Yu, Last Author"
authorNote: "† Equal contribution. * Corresponding author."
image: "/images/publications/my-paper.png"
imageAlt: "Short image description"
summary: "One or two sentences shown on publication lists."
arxivDate: 2026-01-15
publicationDate: 2026-04-20      # omit if not yet published
venue: "Journal or Conference"   # set for accepted or published articles
status: "Published"              # "Accepted" before publication; default "In review"
arxivUrl: "https://arxiv.org/abs/..."
paperUrl: "https://..."
highlighted: true
highlightOrder: 1
---

Detailed abstract or notes go here.
```

Rules:

- `arxivDate` is required for papers and orders the preprints (newest first).
- For a preprint, omit `publicationDate` and `venue`.
- For a research essay, set `kind: essay` and `publicationDate`.
- For an accepted article, set `venue` and `status: "Accepted"`. Add `publicationDate` and the article URL when published.
- `highlighted: true` puts the paper in **Selected publications** on the homepage. `highlightOrder` sets the paper order.
- Add a `## My Contribution` section in the Markdown body when there is a specific contribution to describe.

## Add a blog post

Create `src/content/blogs/<slug>.md`:

```markdown
---
title: "Post Title"
date: 2026-02-01
excerpt: "Short summary shown on the index."
image: "/images/posts/folder/cover.png"
imageAlt: "Cover image description"
showHeroImage: true
show: true
highlighted: false
highlightOrder: 1
tags:
  - Computer Science
  - Physics
---

Markdown body.
```

Posts are ordered by `date`, newest first. Drop images under `public/images/posts/...`.

Use `show: false` for old posts you want to keep in the repository but hide from the public site. Hidden posts are excluded from the homepage, the blog index, and generated blog detail pages.

Use `showHeroImage: false` when the `image` should appear as a card thumbnail but not as the large image at the top of the detail page.

Use `highlighted: true` to show the post on the homepage. `highlightOrder` controls the homepage order.

## Add a project

Create `src/content/projects/<slug>.md`:

```markdown
---
title: "Project Name"
date: 2026-03-01
excerpt: "Short project summary."
image: "/images/projects/cover.png"
imageAlt: "Project screenshot"
showHeroImage: true
highlighted: false
highlightOrder: 1
tags:
  - AI
links:
  - label: "GitHub"
    url: "https://github.com/..."
draft: false
---

Project writeup.
```

`draft: true` hides the project from the index until you flip it.

Use `showHeroImage: false` when the `image` should appear as a card thumbnail but not as the large image at the top of the detail page.

Use `highlighted: true` to show the project on the homepage. `highlightOrder` controls the homepage order.

## CV

Replace `public/files/cv.pdf` when the Academic CV changes. The nav opens the two-page PDF directly in a new tab.

## Comments and theme

Giscus comments live in `src/components/Comments.astro` and follow the page's theme. The theme follows the visitor's local clock: light from 7 a.m. to 7 p.m., dark otherwise. Open pages update automatically. The toggle in `src/layouts/BaseLayout.astro` saves a manual override in `localStorage` until the next 7 a.m./7 p.m. boundary, then resumes automatic mode. Older permanent theme preferences are ignored.

## Icons

All icons (socials, theme toggle, paper/arXiv link prefixes, arrows) live as inline SVGs in `src/components/Icon.astro`. To swap or add an icon, edit that file and reference it as `<Icon name="..." />`.

## Deployment

`.github/workflows/deploy.yml` builds with npm and pushes `dist/` to GitHub Pages. In repo settings, set Pages source to GitHub Actions.

## Visitor statistics

Analytics uses GoatCounter: its dashboard stays private, and the page footer
shows only the current page's public count. To activate:

1. Register at https://www.goatcounter.com/signup for `https://bowenyu066.github.io`.
2. Leave the dashboard private. Enable **Allow adding visitor counts on your website**
   in site settings. This makes counts publicly queryable; it does not expose the dashboard.
3. Set `endpoint` in `public/analytics-config.js` to your `https://ACCOUNT.goatcounter.com`
   address. No password or API key belongs in this repository.
4. Deploy, visit a production page, and verify it appears in the private dashboard.

GoatCounter's default session setting deduplicates repeated views of a page within
one session. The public count therefore represents page visits, not exact unique
people across all time. Public counters may be cached for up to four hours.
Statistics begin when enabled; historical traffic is not recovered.

The shared Astro layout and all standalone Sparkie HTML pages load the same scripts.
Legacy `/sparky/` redirects are counted at their destinations. Local previews,
iframes, and presentation speaker/preview modes are excluded. Paths ignore query
strings and hashes, and `/index.html` is grouped with `/`. New pages show “Views pending” until indexed; failed requests show “Views unavailable”
rather than disappearing or displaying a misleading zero. Counts use an explicit
all-time date range starting January 1, 2000. An empty endpoint
leaves analytics disabled. Labels follow the document language (English/Chinese).

Run `npm run build && node scripts/check-analytics.mjs` for focused checks.
