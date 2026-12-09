import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const publicationFields = z.object({
  title: z.string(),
  authors: z.string(),
  image: z.string(),
  imageAlt: z.string().optional(),
  summary: z.string(),
  highlighted: z.boolean().default(false),
  highlightOrder: z.number().optional(),
});

const publications = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/publications' }),
  schema: z.union([
    publicationFields.extend({
      kind: z.literal('essay'),
      publicationDate: z.coerce.date(),
    }),
    publicationFields.extend({
      kind: z.literal('paper').default('paper'),
      authorNote: z.string().optional(),
      arxivDate: z.coerce.date(),
      publicationDate: z.coerce.date().optional(),
      venue: z.string().optional(),
      status: z.string().default('In review'),
      arxivUrl: z.string().url().optional(),
      paperUrl: z.string().url().optional(),
    }),
  ]),
});

const blogs = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/blogs' }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    excerpt: z.string(),
    authors: z.string().optional(),
    image: z.string().optional(),
    imageAlt: z.string().optional(),
    showHeroImage: z.boolean().default(true),
    tags: z.array(z.string()).optional(),
    categories: z.array(z.string()).optional(),
    show: z.boolean().default(true),
    highlighted: z.boolean().default(false),
    highlightOrder: z.number().optional(),
  }),
});

const projects = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/projects' }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    updated: z.coerce.date().optional(),
    excerpt: z.string(),
    image: z.string().optional(),
    imageAlt: z.string().optional(),
    showHeroImage: z.boolean().default(true),
    tags: z.array(z.string()).optional(),
    links: z.array(z.object({
      label: z.string(),
      url: z.string().url(),
    })).optional(),
    draft: z.boolean().default(false),
    highlighted: z.boolean().default(false),
    highlightOrder: z.number().optional(),
  }),
});

export const collections = { publications, blogs, projects };
