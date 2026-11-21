import { serve } from '@hono/node-server';
import { Hono } from 'hono';
import { readFileSync, existsSync } from 'node:fs';
import { render } from './render.ts';
const app = new Hono();
app.get('/', c => { const page = render(c.req.query('only')); return page ? c.html(page) : c.text('Nie ma takiego slajdu.', 404); });
for (const [name, mime] of [['app.css','text/css'],['app.js','text/javascript']]) {
  app.get('/'+name, c => c.body(readFileSync(new URL(name, import.meta.url), 'utf8'), 200, {'content-type': mime}));
}
app.get('/public/:name', c => {
  const name = c.req.param('name');
  if (!/^[\w-]+\.(svg|json)$/.test(name)) return c.notFound();
  const url = new URL('../public/'+name, import.meta.url);
  if (!existsSync(url)) return c.notFound();
  return c.body(readFileSync(url, 'utf8'), 200, {'content-type': name.endsWith('.svg') ? 'image/svg+xml' : 'application/json'});
});
const port = Number(process.env.PORT ?? 4319);
serve({ fetch: app.fetch, port, hostname: '127.0.0.1' });
console.log(`Checkpoint 2 — model: http://localhost:${port}`);
