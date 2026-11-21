import { mkdirSync, writeFileSync, copyFileSync, cpSync } from 'node:fs';
import { render } from '../src/render.ts';
const root = new URL('../', import.meta.url);
const dest = new URL('dist/', root);
mkdirSync(dest, { recursive: true });
writeFileSync(new URL('index.html', dest), render()!);
for (const name of ['app.css','app.js']) copyFileSync(new URL('src/'+name, root), new URL(name, dest));
cpSync(new URL('public/', root), new URL('public/', dest), { recursive: true });
console.log('Gotowe: dist/index.html — można otworzyć bez serwera i bez internetu.');
