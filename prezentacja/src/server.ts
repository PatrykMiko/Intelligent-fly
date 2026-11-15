import { serve } from '@hono/node-server';
import { Hono } from 'hono';
import { html, raw } from 'hono/html';
import { existsSync, readFileSync } from 'node:fs';
import { slides, type Slide } from './slides.ts';

function slideHtml(s: Slide, n: number, total: number) {
  const notes = s.notes ? html`<aside class="speaker">${raw(s.notes)}</aside>` : '';

  if (s.layout === 'title' || s.layout === 'divider') {
    return html`<section class="slide ${s.layout}" id="${s.id}" data-section="${s.section}">
  <div class="center">
    <h1>${s.title}</h1>
    ${raw(s.body)}
  </div>
  ${notes}
</section>`;
  }

  return html`<section class="slide" id="${s.id}" data-section="${s.section}">
  <header class="sh">
    <h1>${s.title}</h1>
      <span class="count">${n} / ${total}</span>
  </header>
  <div class="sbody"><div class="fit">${raw(s.body)}</div></div>
  ${notes}
</section>`;
}

const app = new Hono();

app.get('/', (c) => {
  const only = c.req.query('only'); // ?only=<id> renders one slide (handy for screenshots)
  const list = slides.map((s, i) => (only && only !== s.id ? null : slideHtml(s, i + 1, slides.length))).filter(Boolean);
  return c.html(html`<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Mucha, która liczy</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap" rel="stylesheet" />
<link rel="stylesheet" href="/app.css" />
</head>
<body>
${list}
<div class="gtimer"><span id="timer">00:00</span><button id="timer-reset" type="button" aria-label="zeruj timer (T)" title="zeruj timer (T)"><svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M13.5 8a5.5 5.5 0 1 1-1.6-3.9" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/><path d="M12.6 1.6v3.1H9.5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg></button></div>
<nav class="hint">← → slajdy · N notatki · T zeruj timer · <button id="fs" type="button">pełny ekran (F)</button></nav>
<script src="/app.js"></script>
</body>
</html>`);
});

const file = (name: string) => readFileSync(new URL(name, import.meta.url), 'utf8');
app.get('/app.css', (c) => c.body(file('app.css'), 200, { 'content-type': 'text/css' }));
app.get('/app.js', (c) => c.body(file('app.js'), 200, { 'content-type': 'text/javascript' }));

// Images and other files from public/ (e.g. /fly.png).
const PUBLIC = new URL('../public/', import.meta.url);
const TYPES: Record<string, string> = { png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', svg: 'image/svg+xml', gif: 'image/gif' };
app.get('/:name{[\\w.-]+\\.(png|jpe?g|svg|gif)}', (c) => {
  const name = c.req.param('name');
  const url = new URL(name, PUBLIC);
  if (!existsSync(url)) return c.notFound();
  return c.body(readFileSync(url), 200, { 'content-type': TYPES[name.split('.').pop()!.toLowerCase()] });
});

const port = Number(process.env.PORT ?? 4318);
serve({ fetch: app.fetch, port });
console.log(`http://localhost:${port}`);
