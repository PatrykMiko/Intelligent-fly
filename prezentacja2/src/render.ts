import { slides } from './slides.ts';
const escape = (value: string) => value.replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
export function render(only?: string) {
  const chosen = slides.filter(s => !only || s.id === only);
  if (!chosen.length) return null;
  return `<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mucha, która liczy — checkpoint 2: model</title><link rel="icon" href="data:,">
<link rel="stylesheet" href="./app.css"></head><body>
${chosen.map(s => `<section class="slide" id="${s.id}" aria-label="${escape(s.title)}"><div class="canvas">
<header><div class="eyebrow">CHECKPOINT 02 <span> / </span> MODEL</div><div class="chapter">${escape(s.chapter)}${s.planned ? '<span class="planned">PLAN</span>' : ''}</div></header>
<h1>${escape(s.title)}</h1><div class="body">${s.body}</div>
<footer><span>${escape(s.source)}</span><span>${String(slides.indexOf(s)+1).padStart(2,'0')} / ${slides.length}</span></footer>
</div><template class="speaker">${escape(s.notes)}</template></section>`).join('\n')}
<aside id="notes" hidden aria-label="Notatki prelegenta"><strong>Notatki prelegenta</strong><p id="notes-text"></p></aside>
<nav class="controls" aria-label="Sterowanie prezentacją"><span id="timer" title="Czas od otwarcia prezentacji">00:00</span><button id="reset" title="Zeruj timer (T)" aria-label="Zeruj timer">↺</button><span class="sep"></span><button id="prev" aria-label="Poprzedni slajd">←</button><span id="position" aria-live="polite"></span><button id="next" aria-label="Następny slajd">→</button><button id="toggle-notes" title="Notatki (N)">Notatki</button><button id="fs" title="Pełny ekran (F)">Pełny ekran</button></nav>
<script src="./app.js"></script></body></html>`;
}
