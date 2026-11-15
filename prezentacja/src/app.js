const slides = [...document.querySelectorAll('.slide')];

// ---------- navigation ----------
function current() {
  const mid = window.innerHeight / 2;
  return Math.max(
    0,
    slides.findIndex((s) => {
      const r = s.getBoundingClientRect();
      return r.top <= mid && r.bottom > mid;
    }),
  );
}

function go(i) {
  const s = slides[Math.max(0, Math.min(slides.length - 1, i))];
  s.scrollIntoView({ behavior: 'smooth' });
  history.replaceState(null, '', '#' + s.id);
}

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  // typing in an input (e.g. the fly demo): keys belong to the input; Esc leaves it
  if (document.activeElement?.tagName === 'INPUT') {
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
  if (['ArrowRight', 'ArrowDown', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); go(current() + 1); }
  if (['ArrowLeft', 'ArrowUp', 'PageUp'].includes(e.key)) { e.preventDefault(); go(current() - 1); }
  if (e.key === 'Home') go(0);
  if (e.key === 'End') go(slides.length - 1);
  if (e.key === 'f' || e.key === 'F') toggleFullscreen();
  if (e.key === 'n' || e.key === 'N') document.body.classList.toggle('show-notes');
  if (e.key === 't' || e.key === 'T') resetTimer();
});

// ---------- fit: scale each slide's content to fill the slide without overflowing ----------
// Scales the box up (to fill short slides) or down (to fit long ones): largest zoom that still fits.
function fitBox(box, fits, max = 1.7) {
  box.style.zoom = String(max);
  if (fits()) return;
  let lo = 0.35;
  let hi = max;
  for (let i = 0; i < 10; i++) {
    const mid = (lo + hi) / 2;
    box.style.zoom = mid.toFixed(3);
    if (fits()) lo = mid;
    else hi = mid;
  }
  box.style.zoom = lo.toFixed(3);
}

function fit() {
  document.querySelectorAll('.sbody').forEach((body) => {
    const inner = body.querySelector('.fit');
    if (!inner) return;
    const codeFits = () => [...inner.querySelectorAll('pre')].every((p) => p.scrollWidth <= p.clientWidth + 1);
    const widthFits = () => inner.scrollWidth <= inner.clientWidth + 1;
    fitBox(inner, () => inner.getBoundingClientRect().height <= body.clientHeight + 1 && codeFits() && widthFits());
  });
}
fit();
addEventListener('resize', fit);
if (document.fonts) document.fonts.ready.then(fit);
addEventListener('load', fit); // images change heights

// ---------- timer: counts from page load; T or the ↺ button resets it ----------
let started = Date.now();
const timerEl = document.getElementById('timer');

function tick() {
  const elapsed = Math.floor((Date.now() - started) / 1000);
  timerEl.textContent = `${String(Math.floor(elapsed / 60)).padStart(2, '0')}:${String(elapsed % 60).padStart(2, '0')}`;
}

function resetTimer() {
  started = Date.now();
  tick();
}
document.getElementById('timer-reset')?.addEventListener('click', resetTimer);
setInterval(tick, 500);
tick();

// ---------- fly demo: type +X / -X, the legs show (state ± X) mod 64 ----------
document.querySelectorAll('.flydemo').forEach((demo) => {
  let state = Number(demo.dataset.state);
  const num = demo.querySelector('.fd-num');
  const sum = demo.querySelector('.fd-sum');
  const last = demo.querySelector('.fd-last');
  const input = demo.querySelector('.fd-input');
  let anim = 0;

  const parse = (str) => str.split(' ').map((p) => p.split(',').map(Number));
  const ease = (k) => (k < 0.5 ? 4 * k * k * k : 1 - (-2 * k + 2) ** 3 / 2); // ease-in-out cubic
  const legs = [...demo.querySelectorAll('.leg')].map((el) => ({
    el,
    bit: Number(el.dataset.bit),
    down: parse(el.dataset.down),
    up: parse(el.dataset.up),
    line: el.querySelector('polyline'),
    foot: el.querySelector('.foot'),
    label: el.querySelector('.lv'),
    drop: el.querySelector('.drop'),
    contact: el.querySelector('.contact'),
    t: el.classList.contains('up') ? 1 : 0, // 0 = on the ground, 1 = raised
    raf: 0,
  }));

  function draw(leg) {
    const k = ease(leg.t);
    const pts = leg.down.map(([x, y], i) => [x + (leg.up[i][0] - x) * k, y + (leg.up[i][1] - y) * k]);
    leg.line.setAttribute('points', pts.slice(0, 3).map((p) => p.join(',')).join(' '));
    const [fx, fy] = pts[2];
    const [gx, gy] = pts[3] ?? pts[2];
    leg.foot.setAttribute('cx', fx);
    leg.foot.setAttribute('cy', fy);
    leg.label.setAttribute('x', fx);
    leg.label.setAttribute('y', fy - 14);
    leg.drop?.setAttribute('x1', fx);
    leg.drop?.setAttribute('y1', fy);
    leg.drop?.setAttribute('x2', gx);
    leg.drop?.setAttribute('y2', gy);
    leg.contact?.setAttribute('cx', gx);
    leg.contact?.setAttribute('cy', gy);
  }

  function moveLeg(leg, target, delay) {
    cancelAnimationFrame(leg.raf);
    const from = leg.t;
    if (from === target) return;
    const t0 = performance.now() + delay;
    const step = (now) => {
      const k = Math.max(0, Math.min(1, (now - t0) / 550));
      leg.t = from + (target - from) * k;
      draw(leg);
      if (k < 1) leg.raf = requestAnimationFrame(step);
    };
    leg.raf = requestAnimationFrame(step);
  }

  function showLegs() {
    legs.forEach((leg) => {
      const up = ((state >> leg.bit) & 1) === 1;
      leg.el.classList.toggle('up', up);
      moveLeg(leg, up ? 1 : 0, leg.bit * 70);
    });
    const parts = [32, 16, 8, 4, 2, 1].filter((v) => state & v);
    sum.textContent = '= ' + (parts.length ? parts.join(' + ') : '0');
  }

  function countTo(from, to) {
    cancelAnimationFrame(anim);
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / 600);
      num.textContent = String(Math.round(from + (to - from) * (1 - (1 - k) ** 3)));
      if (k < 1) anim = requestAnimationFrame(step);
    };
    anim = requestAnimationFrame(step);
  }

  demo.querySelector('.fd-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const m = input.value.replace(/\s+/g, '').replace('−', '-').match(/^([+-]?)(\d{1,2})$/);
    if (!m || Number(m[2]) > 63) {
      last.textContent = 'wpisz +X, -X albo stan, liczby od 0 do 63';
      last.classList.add('err');
      return;
    }
    const x = Number(m[2]);
    let next;
    last.classList.remove('err');
    if (m[1] === '') {
      // no sign: set the state directly
      next = x;
      last.textContent = `stan = ${x}`;
    } else {
      const sign = m[1] === '-' ? -1 : 1;
      const raw = state + sign * x;
      next = ((raw % 64) + 64) % 64;
      last.textContent = `${state} ${sign > 0 ? '+' : '−'} ${x} = ${raw}` + (raw !== next ? `  →  mod 64 = ${next}` : '');
    }
    countTo(state, next);
    state = next;
    showLegs();
    input.select();
  });
});

// ---------- vertex data: hovering an attribute row highlights its floats ----------
document.querySelectorAll('.vdemo').forEach((demo) => {
  demo.querySelectorAll('[data-attr]').forEach((el) => {
    el.addEventListener('mouseenter', () => (demo.dataset.hl = el.dataset.attr));
    el.addEventListener('mouseleave', () => delete demo.dataset.hl);
  });
});

// ---------- camera gizmo: drag to change yaw / pitch, like the app's mouse look ----------
document.querySelectorAll('.camdemo').forEach((demo) => {
  const svg = demo.querySelector('svg');
  let yaw = Number(demo.dataset.yaw);
  let pitch = Number(demo.dataset.pitch);
  const rad = (d) => (d * Math.PI) / 180;
  const A = rad(35); // view azimuth
  const E = rad(22); // view elevation
  const S = 175;
  const CX = 280;
  const CY = 255;

  // world (x, y, z) -> screen, looking at the origin from the front, a bit from above and the side
  const P = ([x, y, z]) => {
    const x1 = x * Math.cos(A) + z * Math.sin(A);
    const z1 = -x * Math.sin(A) + z * Math.cos(A);
    const y2 = y * Math.cos(E) - z1 * Math.sin(E);
    return [CX + S * x1, CY - S * y2];
  };
  const pts = (list) => list.map((p) => P(p).map((v) => v.toFixed(1)).join(',')).join(' ');
  const line = (a, b, cls) => {
    const [x1, y1] = P(a);
    const [x2, y2] = P(b);
    return `<line class="${cls}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" />`;
  };
  const label = (p, text, cls) => {
    const [x, y] = P(p);
    return `<text class="${cls}" x="${x}" y="${y}">${text}</text>`;
  };
  const arc = (f, from, to, n = 24) => Array.from({ length: n + 1 }, (_, i) => f(from + ((to - from) * i) / n));

  function draw() {
    const y = rad(yaw);
    const p = rad(pitch);
    const d = [Math.cos(y) * Math.cos(p), Math.sin(p), Math.sin(y) * Math.cos(p)];
    const h = [d[0], 0, d[2]]; // shadow of d on the ground plane
    const circle = arc((t) => [Math.cos(t), 0, Math.sin(t)], 0, 2 * Math.PI, 72);
    const yawArc = arc((t) => [0.5 * Math.cos(t), 0, 0.5 * Math.sin(t)], 0, y);
    const pitchArc = arc((t) => [0.72 * Math.cos(y) * Math.cos(t), 0.72 * Math.sin(t), 0.72 * Math.sin(y) * Math.cos(t)], 0, p);

    // arrow head in screen space
    const [ox, oy] = P([0, 0, 0]);
    const [tx, ty] = P(d);
    const len = Math.hypot(tx - ox, ty - oy) || 1;
    const ux = (tx - ox) / len;
    const uy = (ty - oy) / len;
    const head = `${tx},${ty} ${tx - 16 * ux - 8 * uy},${ty - 16 * uy + 8 * ux} ${tx - 16 * ux + 8 * uy},${ty - 16 * uy - 8 * ux}`;

    svg.innerHTML = `
      <polygon class="cg-ground" points="${pts(circle)}" />
      ${line([-1.25, 0, 0], [1.25, 0, 0], 'cg-ax x')}${label([1.36, 0, 0], 'x', 'cg-l x')}
      ${line([0, 0, -1.25], [0, 0, 1.25], 'cg-ax z')}${label([0, 0, 1.4], 'z', 'cg-l z')}${label([0, 0, -1.38], '−z', 'cg-l z')}
      ${line([0, 0, 0], [0, 1.2, 0], 'cg-ax y')}${label([0, 1.3, 0], 'y', 'cg-l y')}
      <polyline class="cg-arc yaw" points="${pts(yawArc)}" />
      <polyline class="cg-arc pitch" points="${pts(pitchArc)}" />
      ${line([0, 0, 0], h, 'cg-dash')}${line(h, d, 'cg-dash')}
      ${label(yawArc[12].map((v) => v * 1.3), 'yaw', 'cg-l yaw')}
      ${label(pitchArc[12].map((v) => v * 1.22), 'pitch', 'cg-l pitch')}
      ${line([0, 0, 0], d, 'cg-dir')}<polygon class="cg-head" points="${head}" />
      <circle class="cg-eye" cx="${ox}" cy="${oy}" r="7" />`;

    demo.querySelector('.cam-yaw').textContent = `${yaw.toFixed(1)}°`;
    demo.querySelector('.cam-pitch').textContent = `${pitch.toFixed(1)}°`;
    demo.querySelector('.cam-dir').textContent = `(${d.map((v) => v.toFixed(2)).join(', ')})`;
  }

  let drag = null;
  svg.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY };
    svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  svg.addEventListener('pointermove', (e) => {
    if (!drag) return;
    yaw += (e.clientX - drag.x) * 0.5;
    pitch = Math.max(-89, Math.min(89, pitch - (e.clientY - drag.y) * 0.5));
    if (yaw > 180) yaw -= 360;
    if (yaw <= -180) yaw += 360;
    drag = { x: e.clientX, y: e.clientY };
    draw();
  });
  svg.addEventListener('pointerup', () => (drag = null));
  draw();
});

// ---------- fullscreen: button or F; Esc leaves (browser default) ----------
let fsIndex = 0;
function toggleFullscreen() {
  fsIndex = current();
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen?.().catch(() => {});
}
document.getElementById('fs')?.addEventListener('click', (e) => {
  e.preventDefault();
  toggleFullscreen();
});
document.addEventListener('fullscreenchange', () => {
  fit();
  slides[fsIndex]?.scrollIntoView({ behavior: 'instant' });
  const b = document.getElementById('fs');
  if (b) b.textContent = document.fullscreenElement ? 'wyjdź z pełnego ekranu (F)' : 'pełny ekran (F)';
});
