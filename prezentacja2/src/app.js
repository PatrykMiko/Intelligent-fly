// Navigation, notes and timer adapted from prezentacja/. No model runs in the browser.
const slides = [...document.querySelectorAll('.slide')];
let index = 0;
let started = Date.now();
const byId = id => document.getElementById(id);
function fit() { document.documentElement.style.setProperty('--scale', String(Math.min(innerWidth / 1280, innerHeight / 720))); }
function update() {
  byId('position').textContent = `${index + 1} / ${slides.length}`;
  byId('prev').disabled = index === 0;
  byId('next').disabled = index === slides.length - 1;
  byId('notes-text').textContent = slides[index]?.querySelector('.speaker')?.content.textContent ?? '';
}
function go(next, smooth = true) {
  index = Math.max(0, Math.min(slides.length - 1, next));
  slides[index].scrollIntoView({ behavior: smooth && !matchMedia('(prefers-reduced-motion: reduce)').matches ? 'smooth' : 'instant' });
  history.replaceState(null, '', '#' + slides[index].id);
  update();
}
function notes() { byId('notes').hidden = !byId('notes').hidden; byId('toggle-notes').setAttribute('aria-pressed', String(!byId('notes').hidden)); }
function fullscreen() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  else document.documentElement.requestFullscreen?.().catch(() => {});
}
function tick() {
  const s = Math.floor((Date.now() - started) / 1000);
  byId('timer').textContent = `${String(Math.floor(s / 60)).padStart(2,'0')}:${String(s % 60).padStart(2,'0')}`;
}
function reset() { started = Date.now(); tick(); }
byId('prev').onclick = () => go(index - 1);
byId('next').onclick = () => go(index + 1);
byId('toggle-notes').onclick = notes;
byId('toggle-notes').setAttribute('aria-pressed','false');
byId('reset').onclick = reset;
byId('fs').onclick = fullscreen;
addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName ?? '')) return;
  if (['ArrowRight','ArrowDown','PageDown',' '].includes(e.key)) { e.preventDefault(); go(index+1); }
  else if (['ArrowLeft','ArrowUp','PageUp'].includes(e.key)) { e.preventDefault(); go(index-1); }
  else if (e.key === 'Home') { e.preventDefault(); go(0); }
  else if (e.key === 'End') { e.preventDefault(); go(slides.length-1); }
  else if (e.key.toLowerCase() === 'n') notes();
  else if (e.key.toLowerCase() === 't') reset();
  else if (e.key.toLowerCase() === 'f') fullscreen();
  else if (e.key === 'Escape' && !byId('notes').hidden) notes();
});
let scrollFrame;
addEventListener('scroll', () => {
  cancelAnimationFrame(scrollFrame);
  scrollFrame = requestAnimationFrame(() => {
    const next = slides.findIndex(s => { const r=s.getBoundingClientRect(); return r.top <= innerHeight/2 && r.bottom > innerHeight/2; });
    if (next >= 0 && next !== index) { index=next; update(); }
  });
}, { passive:true });
addEventListener('resize', () => { fit(); slides[index]?.scrollIntoView({ behavior:'instant' }); });
addEventListener('fullscreenchange', () => { fit(); byId('fs').textContent=document.fullscreenElement?'Wyjdź z pełnego ekranu':'Pełny ekran'; });
addEventListener('hashchange', () => { const n=slides.findIndex(s => '#'+s.id===location.hash); if(n>=0)go(n,false); });
fit(); update(); tick(); setInterval(tick,500);
const initial=slides.findIndex(s => '#'+s.id===location.hash);
if(initial>=0)go(initial,false);
