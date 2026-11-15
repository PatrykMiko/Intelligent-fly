// All slide content. Each slide: where it belongs (section), how it looks (layout), what it shows
// (body, raw HTML built with the helpers below) and what to say (notes, shown with the N key).
// Slides stay short on purpose: pictures, numbers and code. The explaining happens out loud.

export type Section = 'intro' | 'patryk' | 'wojtek' | 'demo';
export type Slide = {
  id: string;
  section: Section;
  layout?: 'title' | 'divider' | 'default';
  title: string;
  body: string;
  notes?: string;
};

// ---------------------------------------------------------------- helpers

const ul = (items: string[], cls = '') => `<ul class="pts ${cls}">${items.map((i) => `<li>${i}</li>`).join('')}</ul>`;
const ol = (items: string[]) => `<ol class="steps">${items.map((i) => `<li>${i}</li>`).join('')}</ol>`;
const cols = (...c: string[]) => `<div class="cols">${c.map((x) => `<div class="col">${x}</div>`).join('')}</div>`;
const lab = (t: string) => `<h2 class="lab">${t}</h2>`;
/** Three side-by-side items: a heading and one line each, no boxes. */
const trio = (items: [string, string, string?][]) =>
  `<div class="trio">${items.map(([h, t, art]) => `<div>${art ?? ''}<h3>${h}</h3><p>${t}</p></div>`).join('')}</div>`;
/** A picture with its credit line (author · license · source). */
const fig = (src: string, credit: string, cls = '') =>
  `<figure class="fig ${cls}"><img src="/${src}" alt="" /><figcaption>${credit}</figcaption></figure>`;
const COMMONS = 'Wikimedia Commons';

/** Boxes connected by arrows; `arrow` is a small label on the arrow before the box. */
const flow = (items: { t: string; s?: string; arrow?: string; hl?: boolean }[]) =>
  `<div class="flow">${items
    .map(
      (i, n) =>
        `${n ? `<span class="arr">${i.arrow ? `<em>${i.arrow}</em>` : ''}→</span>` : ''}<div class="fb ${i.hl ? 'hl' : ''}"><b>${i.t}</b>${i.s ? `<span>${i.s}</span>` : ''}</div>`,
    )
    .join('')}</div>`;

// ---------------------------------------------------------------- Patryk's diagrams

/**
 * Interactive fly in an isometric view: six legs, a foot on the ground = 0, a raised foot = 1.
 * One side holds bits 0-2 (values 1, 2, 4), the other bits 3-5 (8, 16, 32), front to back.
 * Every leg has two poses ([hip, knee, foot, foot's shadow on the ground]); they are built in 3D,
 * projected (orthographic, so interpolating the 2D points = interpolating in 3D) and app.js
 * animates between them when you type +X / -X.
 */
function flyDemo(start = 37) {
  type V3 = [number, number, number]; // x: along the body (head at -x), s: sideways, z: up
  type Pt = [number, number];
  const A = (22 * Math.PI) / 180; // turn around the vertical axis
  const E = (55 * Math.PI) / 180; // how much we look from above
  const SC = 130;
  const CX = 0; // the viewBox is fitted to the drawing afterwards
  const CY = 0;
  const depth = ([x, s]: V3) => x * Math.sin(A) + s * Math.cos(A); // bigger = closer to the viewer
  const P = ([x, s, z]: V3): Pt => {
    const u = x * Math.cos(A) - s * Math.sin(A);
    return [CX + SC * u, CY - SC * z * Math.cos(E) + SC * depth([x, s, z]) * Math.sin(E)];
  };
  const r1 = (n: number) => Math.round(n * 10) / 10;
  const str = (pts: Pt[]) => pts.map(([x, y]) => `${r1(x)},${r1(y)}`).join(' ');

  // [hip x, knee x (down), foot x] for front, middle and back legs
  const LEGS = [
    { hip: -0.5, knee: -0.82, foot: -1.08 },
    { hip: -0.28, knee: -0.28, foot: -0.22 },
    { hip: -0.06, knee: 0.34, foot: 0.7 },
  ];
  const poses = (l: (typeof LEGS)[number], side: 1 | -1) => {
    const hip: V3 = [l.hip, side * 0.2, 0.45];
    const downFoot: V3 = [l.foot, side * 1.3, 0];
    const upFoot: V3 = [l.foot, side * 1.32, 0.75];
    const down = [hip, [l.knee, side * 0.85, 0.7] as V3, downFoot, downFoot];
    const up = [hip, [l.knee * 0.9, side * 0.82, 1.0] as V3, upFoot, [upFoot[0], upFoot[1], 0] as V3];
    return { down: down.map(P), up: up.map(P), depth: depth(hip) };
  };

  const leg = (bit: number, l: (typeof LEGS)[number], side: 1 | -1) => {
    const { down, up, depth: d } = poses(l, side);
    const isUp = ((start >> bit) & 1) === 1;
    const now = isUp ? up : down;
    const [, , foot, shadow] = now;
    const html = `<g class="leg ${isUp ? 'up' : ''}" data-bit="${bit}" data-down="${str(down)}" data-up="${str(up)}">
      <ellipse class="contact" cx="${r1(shadow[0])}" cy="${r1(shadow[1])}" rx="11" ry="5" />
      <line class="drop" x1="${r1(foot[0])}" y1="${r1(foot[1])}" x2="${r1(shadow[0])}" y2="${r1(shadow[1])}" />
      <polyline points="${str(now.slice(0, 3))}" />
      <circle class="foot" cx="${r1(foot[0])}" cy="${r1(foot[1])}" r="6" />
      <text class="lv" x="${r1(foot[0])}" y="${r1(foot[1] - 14)}">${1 << bit}</text>
    </g>`;
    return { html, d };
  };
  const all = [...LEGS.map((l, i) => leg(i, l, -1)), ...LEGS.map((l, i) => leg(i + 3, l, 1))];
  const bodyDepth = depth([-0.3, 0, 0]);
  const behind = all.filter((l) => l.d < bodyDepth).map((l) => l.html).join('');
  const inFront = all.filter((l) => l.d >= bodyDepth).map((l) => l.html).join('');

  // ground: a square with a grid
  const G = 1.6;
  const ground = str([[-G, -G, 0], [G, -G, 0], [G, G, 0], [-G, G, 0]].map((p) => P(p as V3)));
  const grid = [-1, -0.5, 0, 0.5, 1]
    .flatMap((t) => [
      [P([t * G, -G, 0]), P([t * G, G, 0])],
      [P([-G, t * G, 0]), P([G, t * G, 0])],
    ])
    .map(([a, b]) => `<line class="grid" x1="${r1(a[0])}" y1="${r1(a[1])}" x2="${r1(b[0])}" y2="${r1(b[1])}" />`)
    .join('');

  // body: ellipses placed at projected points, rotated along the body's on-screen direction
  const [ax, ay] = P([1, 0, 0]);
  const [ox, oy] = P([0, 0, 0]);
  const ang = r1((Math.atan2(ay - oy, ax - ox) * 180) / Math.PI);
  const blob = (c: V3, rx: number, ry: number, cls: string, rot = ang) => {
    const [x, y] = P(c);
    return `<ellipse class="${cls}" cx="${r1(x)}" cy="${r1(y)}" rx="${rx}" ry="${ry}" transform="rotate(${rot} ${r1(x)} ${r1(y)})" />`;
  };
  const body = [
    blob([0.6, 0, 0.55], 78, 44, 'body'), // abdomen
    blob([-0.28, 0, 0.55], 50, 42, 'body'), // thorax
    blob([-0.8, 0, 0.6], 31, 31, 'body'), // head
    blob([-0.9, -0.15, 0.68], 13, 16, 'eye'),
    blob([-0.9, 0.15, 0.68], 13, 16, 'eye'),
  ].join('');

  const extent: Pt[] = [
    ...[[-G, -G, 0], [G, -G, 0], [G, G, 0], [-G, G, 0]].map((p) => P(p as V3)),
    ...LEGS.flatMap((l) => [-1, 1].flatMap((sd) => { const q = poses(l, sd as 1 | -1); return [...q.down, ...q.up]; })),
  ];
  const minX = Math.min(...extent.map((p) => p[0])) - 30;
  const maxX = Math.max(...extent.map((p) => p[0])) + 30;
  const minY = Math.min(...extent.map((p) => p[1])) - 40; // room for the labels above raised feet
  const maxY = Math.max(...extent.map((p) => p[1])) + 20;
  const viewBox = [minX, minY, maxX - minX, maxY - minY].map(r1).join(' ');

  const parts = [32, 16, 8, 4, 2, 1].filter((v) => start & v);
  return `<div class="flydemo" data-state="${start}">
    <svg class="fly-svg" viewBox="${viewBox}" aria-label="mucha: noga w górze = 1">
      <polygon class="ground" points="${ground}" />${grid}
      ${behind}${body}${inFront}
    </svg>
    <div class="fd-read"><span class="fd-num">${start}</span><span class="fd-sum">= ${parts.join(' + ')}</span></div>
    <p class="fd-last">&nbsp;</p>
    <form class="fd-form"><input class="fd-input" placeholder="+13, -5 albo 37" autocomplete="off" spellcheck="false" /><button type="submit">Enter</button></form>
  </div>`;
}

const BASELINES: [string, string, number[], (number[] | null)][] = [
  // model, params, onehot [pairs, new X, states], binary [pairs, new X, states]
  ['liniowy', '426', [0.01, 0.005, 0.017], null],
  ['MLP', '24 406', [0.921, 0.023, 0.934], [0.987, 0.982, 0.984]],
  ['Elman', '24 406', [0.998, 0.028, 0.998], [0.986, 0.986, 0.985]],
  ['GRU', '24 126', [0.978, 0.016, 0.974], [0.989, 0.985, 0.973]],
  ['LSTM', '24 706', [0.961, 0.011, 0.959], [0.991, 0.989, 0.991]],
  ['Transformer', '26 610', [0.996, 0.004, 0.996], [1.0, 1.0, 1.0]],
];
function baselinesTable() {
  const cell = (v: number) => `<td class="${v < 0.1 ? 'bad' : v > 0.95 ? 'good' : ''}">${v.toFixed(3).replace('.', ',')}</td>`;
  return `<table class="tbl">
    <thead>
      <tr><th rowspan="2">model</th><th rowspan="2">parametry</th><th colspan="3">kodowanie <b>onehot</b></th><th colspan="3">kodowanie <b>binary</b></th></tr>
      <tr><th>nowe pary</th><th>nowe X</th><th>nowe stany</th><th>nowe pary</th><th>nowe X</th><th>nowe stany</th></tr>
    </thead>
    <tbody>${BASELINES.map(
      ([m, p, oh, bin]) =>
        `<tr><td class="m">${m}</td><td class="num">${p}</td>${oh.map(cell).join('')}${bin ? bin.map(cell).join('') : '<td class="na" colspan="3">—</td>'}</tr>`,
    ).join('')}</tbody>
  </table>
  <p class="tcap">dokładność „exact”, 5 ziaren, średnia · <code>docs/wyniki_auto.md</code></p>`;
}

// ---------------------------------------------------------------- Wojtek's diagrams

/**
 * Real floats of the floor's first vertex (and the start of the next one), grouped the way the
 * VAO reads them, plus one row per attribute linking the LinkAttrib call to the shader input.
 */
function vertexData() {
  const ATTRS = [
    { key: 'pos', name: 'position', loc: 0, n: 3, input: 'in vec3 aPos' },
    { key: 'nrm', name: 'normal', loc: 1, n: 3, input: 'in vec3 normal' },
    { key: 'col', name: 'color', loc: 2, n: 3, input: 'in vec3 aColor' },
    { key: 'uv', name: 'texUV', loc: 3, n: 2, input: 'in vec2 aTex' },
  ];
  const v0 = [-1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0]; // front-left corner of the floor
  const v1 = [-1, 0, -1, 0, 1]; // next vertex (back-left), first few floats
  const f = (x: number) => x.toFixed(1);

  let i = 0;
  let offset = 0;
  const groups = ATTRS.map((a) => {
    const cells = v0.slice(i, i + a.n).map((x) => `<span class="cell">${f(x)}</span>`).join('');
    const html = `<div class="vg ${a.key}" style="flex:${a.n}" data-attr="${a.key}">
      <span class="vg-name">${a.name}</span>
      <div class="cells">${cells}</div>
      <span class="vg-off">${offset}</span>
    </div>`;
    i += a.n;
    offset += a.n * 4;
    return html;
  }).join('');
  const next = `<div class="vg next" style="flex:${v1.length}">
      <span class="vg-name">następny wierzchołek…</span>
      <div class="cells">${v1.map((x) => `<span class="cell">${f(x)}</span>`).join('')}</div>
      <span class="vg-off">44</span>
    </div>`;

  let off = 0;
  const rows = ATTRS.map((a) => {
    const row = `<div class="va ${a.key}" data-attr="${a.key}">
      <code class="va-call">vao.LinkAttrib(vbo, <b>${a.loc}</b>, <b>${a.n}</b>, GL_FLOAT, <b>44</b>, (void *)<b>${off}</b>);</code>
      <span class="va-arrow">→</span>
      <code class="va-in">layout (location = <b>${a.loc}</b>) ${a.input};</code>
    </div>`;
    off += a.n * 4;
    return row;
  }).join('');

  return `<div class="vdemo">
    <div class="vstrip">
      <div class="v0">${groups}<span class="vstride">stride = 44 B · 11 × float</span></div>
      ${next}
    </div>
    <div class="vattrs">${rows}</div>
  </div>`;
}

// ---------------------------------------------------------------- coordinate systems (model, world, view, clip)

type V3 = [number, number, number];

/** Small 3D toolkit for static SVG drawings: rotations, an oblique view, and shaded cubes. */
const rotY = ([x, y, z]: V3, a: number): V3 => [x * Math.cos(a) + z * Math.sin(a), y, -x * Math.sin(a) + z * Math.cos(a)];
const rotX = ([x, y, z]: V3, a: number): V3 => [x, y * Math.cos(a) - z * Math.sin(a), y * Math.sin(a) + z * Math.cos(a)];
const add3 = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const r1 = (n: number) => Math.round(n * 10) / 10;

/** Looks at the scene a little from the side (azimuth) and from above (elevation). Returns screen x, y and depth (bigger = closer). */
function viewer(cx: number, cy: number, scale: number, azimuthDeg = 35, elevationDeg = 22) {
  const A = (azimuthDeg * Math.PI) / 180;
  const E = (elevationDeg * Math.PI) / 180;
  return ([x, y, z]: V3) => {
    const u = x * Math.cos(A) + z * Math.sin(A);
    const z1 = -x * Math.sin(A) + z * Math.cos(A);
    return { x: cx + scale * u, y: cy - scale * (y * Math.cos(E) - z1 * Math.sin(E)), d: z1 * Math.cos(E) + y * Math.sin(E) };
  };
}

const CUBE_FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]];
/** Unit cube corners (-0.5..0.5), index = x*4 + y*2 + z. */
const cubeCorners = (): V3[] => [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [((i >> 2) & 1) - 0.5, ((i >> 1) & 1) - 0.5, (i & 1) - 0.5]);

/** Filled, flat-shaded cube faces drawn back to front (painter's algorithm). */
function shadedCube(corners: V3[], view: ReturnType<typeof viewer>) {
  const light: V3 = [0.4, 0.8, 0.45];
  const faces = CUBE_FACES.map((f) => {
    const p = f.map((i) => corners[i]);
    const e1 = [p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]];
    const e2 = [p[3][0] - p[0][0], p[3][1] - p[0][1], p[3][2] - p[0][2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const len = Math.hypot(n[0], n[1], n[2]) || 1;
    const lit = Math.abs(n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / len / Math.hypot(...light);
    const pts = p.map(view);
    return { pts, depth: pts.reduce((a, q) => a + q.d, 0) / 4, k: 0.55 + 0.45 * lit };
  });
  faces.sort((a, b) => a.depth - b.depth);
  const base = [194, 80, 26];
  return faces
    .map((f) => `<polygon class="cs-face" points="${f.pts.map((q) => `${r1(q.x)},${r1(q.y)}`).join(' ')}" fill="rgb(${base.map((c) => Math.round(c * f.k + 255 * (1 - f.k) * 0.25)).join(',')})" />`)
    .join('');
}

function axes(origin: V3, len: number, view: ReturnType<typeof viewer>, labels = true, cls = '') {
  const o = view(origin);
  return (['x', 'y', 'z'] as const)
    .map((k, i) => {
      const tip = [...origin] as V3;
      tip[i] += len;
      const t = view(tip);
      const l = view([tip[0] + (i === 0 ? 0.18 : 0), tip[1] + (i === 1 ? 0.18 : 0), tip[2] + (i === 2 ? 0.22 : 0)] as V3);
      return `<line class="cs-ax ${k} ${cls}" x1="${r1(o.x)}" y1="${r1(o.y)}" x2="${r1(t.x)}" y2="${r1(t.y)}" />${labels ? `<text class="cs-l ${k}" x="${r1(l.x)}" y="${r1(l.y)}">${k}</text>` : ''}`;
    })
    .join('');
}

const seg = (a: V3, b: V3, view: ReturnType<typeof viewer>, cls: string) => {
  const p = view(a);
  const q = view(b);
  return `<line class="${cls}" x1="${r1(p.x)}" y1="${r1(p.y)}" x2="${r1(q.x)}" y2="${r1(q.y)}" />`;
};

/** Four panels: the same cube in local, world, view and clip/NDC space, with the matrices between them. */
function coordSpaces() {
  const W = 400; // panel width
  const GAP = 90; // room for the arrow between panels
  const panelX = (i: number) => i * (W + GAP);
  const CY = 230;

  // 1) local space: the cube around its own origin
  const v1 = viewer(panelX(0) + W / 2 - 10, CY, 122);
  const local = cubeCorners();
  const p1 = `${axes([0, 0, 0], 1.25, v1)}${shadedCube(local, v1)}${axes([0, 0, 0], 1.25, v1, false, 'over')}`;

  // 2) world space: moved and rotated over a floor grid
  const v2 = viewer(panelX(1) + W / 2, CY + 30, 72);
  const model = (p: V3): V3 => add3(rotY([p[0] * 0.9, p[1] * 0.9, p[2] * 0.9], (35 * Math.PI) / 180), [1.1, 0.45, -0.9]);
  const grid = [-2, -1, 0, 1, 2]
    .flatMap((t) => [seg([t, 0, -2], [t, 0, 2], v2, 'cs-grid'), seg([-2, 0, t], [2, 0, t], v2, 'cs-grid')])
    .join('');
  const p2 = `${grid}${axes([0, 0, 0], 1.6, v2)}${shadedCube(local.map(model), v2)}`;

  // 3) view space: camera at the origin looking down -z, its frustum, the cube in front
  const v3 = viewer(panelX(2) + W / 2 + 75, CY - 10, 64, 62, 18);
  const viewPos = (p: V3): V3 => add3(rotX(rotY([p[0] * 0.9, p[1] * 0.9, p[2] * 0.9], (30 * Math.PI) / 180), 0.15), [0.35, -0.25, -2.6]);
  const tanH = Math.tan((30 * Math.PI) / 180);
  const far = -4;
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([sx, sy]) => [sx * tanH * -far, sy * tanH * -far, far] as V3);
  const frustum =
    corners.map((c) => seg([0, 0, 0], c, v3, 'cs-fr')).join('') +
    corners.map((c, i) => seg(c, corners[(i + 1) % 4], v3, 'cs-fr')).join('');
  const cam = v3([0, 0, 0]);
  const viewCube = local.map(viewPos);
  const p3 = `${frustum}${axes([0, 0, 0], 1.1, v3)}${shadedCube(viewCube, v3)}<circle class="cs-cam" cx="${r1(cam.x)}" cy="${r1(cam.y)}" r="9" />`;

  // 4) clip -> NDC: the real perspective projection (fov 60°, near 0.5, far 6), divided by w
  const f = 1 / tanH;
  const n = 0.5;
  const fa = 6;
  const project = ([x, y, z]: V3): V3 => {
    const w = -z;
    return [(f * x) / w, (f * y) / w, (((fa + n) / (n - fa)) * z + (2 * fa * n) / (n - fa)) / w];
  };
  const v4 = viewer(panelX(3) + W / 2, CY, 104);
  const box = cubeCorners().map(([x, y, z]) => [x * 2, y * 2, z * 2] as V3);
  const boxEdges = [[0, 1], [1, 3], [3, 2], [2, 0], [4, 5], [5, 7], [7, 6], [6, 4], [0, 4], [1, 5], [2, 6], [3, 7]]
    .map(([a, b]) => seg(box[a], box[b], v4, 'cs-box'))
    .join('');
  // NDC is left-handed (+z goes into the screen); flip z so the picture keeps the same orientation as the others
  const ndcCube = viewCube.map(project).map(([x, y, z]) => [x, y, -z] as V3);
  const p4 = `${boxEdges}${shadedCube(ndcCube, v4)}${[[-1, '−1'], [1, '1']].map(([v, t]) => { const q = v4([v as number, -1, 1]); return `<text class="cs-tick" x="${r1(q.x)}" y="${r1(q.y + 22)}">${t}</text>`; }).join('')}`;

  const labels = ['lokalne', 'świat', 'kamera', 'clip → NDC'];
  const subs = ['współrzędne z pliku', 'gdzie stoi obiekt', 'kamera w (0,0,0), patrzy w −z', 'sześcian −1..1, dzielenie przez −z'];
  const mats = ['model', 'view', 'projekcja'];
  const total = 4 * W + 3 * GAP;
  const titles = labels
    .map((l, i) => `<text class="cs-title" x="${panelX(i) + W / 2}" y="448">${l}</text><text class="cs-sub" x="${panelX(i) + W / 2}" y="484">${subs[i]}</text>`)
    .join('');
  const arrows = mats
    .map((m, i) => {
      const x = panelX(i) + W + GAP / 2;
      return `<text class="cs-mat" x="${x}" y="${CY - 22}">${m}</text><path class="cs-arrow" d="M ${x - 30} ${CY} L ${x + 26} ${CY} M ${x + 14} ${CY - 9} L ${x + 26} ${CY} L ${x + 14} ${CY + 9}" />`;
    })
    .join('');
  return `<svg class="cs-svg" viewBox="0 0 ${total} 500" role="img" aria-label="ten sam sześcian w przestrzeni lokalnej, świata, kamery i clip">
    ${p1}${p2}${p3}${p4}${arrows}${titles}
  </svg>`;
}

// ---------------------------------------------------------------- light types (small authored illustrations)

const LIGHT_ART = {
  point: `<svg class="lt-svg" viewBox="0 0 300 190" aria-hidden="true">
    <defs>
      <radialGradient id="lt-glow"><stop offset="0" stop-color="#f6b93b" stop-opacity=".75" /><stop offset="1" stop-color="#f6b93b" stop-opacity="0" /></radialGradient>
      <linearGradient id="lt-pfloor" x1="0" x2="1"><stop offset="0" stop-color="#d9d2c3" /><stop offset=".5" stop-color="#f7dfa6" /><stop offset="1" stop-color="#d9d2c3" /></linearGradient>
    </defs>
    <rect x="10" y="160" width="280" height="18" rx="4" fill="url(#lt-pfloor)" />
    <circle cx="150" cy="70" r="74" fill="url(#lt-glow)" />
    ${[0, 45, 90, 135, 180, 225, 270, 315].map((a) => { const r = (a * Math.PI) / 180; return `<line class="lt-ray" x1="${r1(150 + 22 * Math.cos(r))}" y1="${r1(70 + 22 * Math.sin(r))}" x2="${r1(150 + 48 * Math.cos(r))}" y2="${r1(70 + 48 * Math.sin(r))}" />`; }).join('')}
    <circle cx="150" cy="70" r="14" fill="#f2a516" />
  </svg>`,
  directional: `<svg class="lt-svg" viewBox="0 0 300 190" aria-hidden="true">
    <rect x="10" y="160" width="280" height="18" rx="4" fill="#f7dfa6" />
    <circle cx="44" cy="34" r="20" fill="#f2a516" />
    ${[0, 1, 2, 3, 4].map((i) => `<path class="lt-dir" d="M ${78 + i * 38} 28 L ${122 + i * 38} 146 M ${113 + i * 38} 136 L ${122 + i * 38} 146 L ${125 + i * 38} 133" />`).join('')}
  </svg>`,
  spot: `<svg class="lt-svg" viewBox="0 0 300 190" aria-hidden="true">
    <defs>
      <linearGradient id="lt-cone" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f6b93b" stop-opacity=".7" /><stop offset="1" stop-color="#f6b93b" stop-opacity=".12" /></linearGradient>
      <radialGradient id="lt-spot"><stop offset="0" stop-color="#fbe2a4" /><stop offset=".75" stop-color="#f7dfa6" /><stop offset="1" stop-color="#f7dfa6" stop-opacity="0" /></radialGradient>
    </defs>
    <rect x="10" y="160" width="280" height="18" rx="4" fill="#d9d2c3" />
    <polygon points="150,34 92,166 208,166" fill="url(#lt-cone)" />
    <ellipse cx="150" cy="168" rx="66" ry="10" fill="url(#lt-spot)" />
    <path d="M 136 20 L 164 20 L 158 38 L 142 38 Z" fill="#3b352d" />
    <circle cx="150" cy="38" r="5" fill="#f2a516" />
  </svg>`,
};

/** Interactive yaw/pitch gizmo; app.js draws it and lets you drag to rotate (like the app's camera). */
function camDemo() {
  return `<div class="camdemo" data-yaw="35" data-pitch="30">
    <svg class="cam-svg" viewBox="0 0 560 420" aria-label="kierunek kamery z yaw i pitch"></svg>
    <div class="cam-read">
      <span>yaw <b class="cam-yaw"></b></span>
      <span>pitch <b class="cam-pitch"></b></span>
      <span>Orientation <b class="cam-dir"></b></span>
    </div>
    <p class="cam-formula">(cos yaw · cos pitch, sin pitch, sin yaw · cos pitch)</p>
  </div>`;
}

// ---------------------------------------------------------------- slides

export const slides: Slide[] = [
  // ============================================================ intro
  {
    id: 'title',
    section: 'intro',
    layout: 'title',
    title: 'Mucha, która liczy',
    body: `<p class="sub">Sieć o strukturze mózgu muszki owocówki uczy się dodawać mod 64 · wizualizacja w C++ / OpenGL</p>
      <div class="who2">
        <div><b>Patryk</b><span>model · Python / PyTorch</span></div>
        <div><b>Wojciech</b><span>wizualizacja · C++ / OpenGL</span></div>
      </div>`,
  },
  {
    id: 'agenda',
    section: 'intro',
    title: 'Plan',
    body: `<div class="agenda">
      <p><b>Model</b><span>Patryk · do 10 min</span></p>
      <p><b>OpenGL</b><span>Wojciech</span></p>
      <p><b>Demo</b><span>Wojciech</span></p>
    </div>`,
  },

  // ============================================================ Patryk
  {
    id: 'p-start',
    section: 'patryk',
    layout: 'divider',
    title: 'Model',
    body: `<p class="sub">Patryk · Python / PyTorch</p>`,
    notes: 'Timer w rogu startuje na tym slajdzie: żółty po 8 min, czerwony po 10.',
  },
  {
    id: 'p-goal',
    section: 'patryk',
    title: 'Co robimy',
    body: ul([
      'dodawanie i odejmowanie <b>mod 64</b>',
      'struktura połączeń z <b>mózgu muszki</b>: 166&nbsp;tys. neuronów, 25,6&nbsp;mln połączeń',
      'połączenia <b>stałe</b>, uczymy wejście, odczyt i parametry neuronów',
      'dziś: <b>mały graf losowy</b>',
    ]),
    notes:
      'Uczymy sieć dodawania i odejmowania mod 64; docelowo sieć o strukturze connectome. Moja część to model i eksperymenty (Python/PyTorch), kolega robi wizualizację (OpenGL). Pokazujemy: zadanie, testy, modele porównawcze i wyniki na małym grafie. Connectome jest następny.',
  },
  {
    id: 'p-task',
    section: 'patryk',
    title: 'Zadanie',
    body: cols(
      ul([
        'stan: <b>0–63</b> na 6 nogach',
        'instrukcja <code>±X</code> na ekranie <b>8×8</b>',
        '<code>(stan ± X) mod 64</code>',
        'epizod: <b>16</b> instrukcji',
        'model liniowy: strata <b>0,693 = ln 2</b>, rzut monetą',
      ]),
      flyDemo(),
    ),
    notes:
      'Stan to liczba 0-63 na 6 nogach. Instrukcja +X/-X na ekranie 8×8, nowy stan = (stan ± X) mod 64, epizod to 16 instrukcji. Czemu to trudne: bit wyniku to XOR bitu stanu, bitu X i przeniesienia. Model liniowy ma stratę 0,69, czyli rzut monetą.',
  },
  {
    id: 'p-test',
    section: 'patryk',
    title: 'Jak testujemy',
    body: `${trio([
      ['Nowe pary', '(stan, X) spoza treningu'],
      ['Nowe X', 'X spoza treningu'],
      ['Nowe stany', 'stany spoza treningu'],
    ])}
    ${ul(['5 ziaren losowych: średnia ± odchylenie', 'dwa kodowania ekranu: <b>onehot</b> (1 piksel = 1 liczba) i <b>binary</b>'])}`,
    notes:
      'Uczciwy test: w testach model dostaje rzeczy niewidziane w treningu: nowe pary, nowe X, nowe stany. Każdy wynik to 5 ziaren. Dwa kodowania ekranu: onehot i binary.',
  },
  {
    id: 'p-baselines',
    section: 'patryk',
    title: 'Modele porównawcze',
    body: baselinesTable(),
    notes:
      'Sześć modeli o podobnej liczbie parametrów (ok. 24 tys.). Na binary wszystkie poza liniowym uczą się i uogólniają, Transformer ma 1,000. Na onehot nowe X są nierozwiązywalne dla każdego modelu: zapalony piksel nieznanej wartości nie niesie wiedzy, to błąd kodowania, nie modelu. Najmłodszy bit uczy się pierwszy, bit 5 ostatni.',
  },
  {
    id: 'p-graph',
    section: 'patryk',
    title: 'Model na grafie',
    body: cols(
      `<p class="plain">graf losowy: 3&nbsp;616 neuronów, 95&nbsp;188 połączeń</p>
      ${ol(['<b>79%</b> neuronów nasyconych: brak uczenia', '<b>zerowanie stanu</b> przed instrukcją: uczy się', '<b>weight decay</b>: mniej przeuczenia'])}`,
      `<div class="result"><span class="rv">0,757 ± 0,145</span><span class="rl">niewidziane pary, 5 ziaren</span><span class="rs">4 z 5 ziaren: 0,82 · GRU: ≈ 0,98</span></div>`,
    ),
    notes:
      'Sieć o ustalonych połączeniach; uczymy wejście, odczyt i parametry neuronów (próg, szybkość reakcji, wzmocnienie). Mały graf losowy, ok. 3600 neuronów i 95 tys. połączeń. Najpierw sieć była zalana sygnałem (79% nasyconych), zerowanie stanu naprawiło uczenie, weight decay ograniczył przeuczenie. Wynik 0,757 ± 0,145; cztery z pięciu ziaren 0,82, jedno wystartowało późno (0,51). GRU ma ok. 0,98.',
  },
  {
    id: 'p-conclusions',
    section: 'patryk',
    title: 'Wnioski',
    body: cols(
      ul([
        'zadanie <b>rozwiązywalne</b>',
        '<b>kodowanie wejścia</b> decyduje o uogólnianiu',
        'stała struktura <b>się uczy</b>, ale słabiej',
        '<b>pamięć</b> trudna: GRU ≈ 0,45, LSTM ≈ 0,8',
      ]),
      `${lab('Ograniczenia')}${ul(['graf losowy, nie connectome', 'stan zerowany między instrukcjami', 'duży rozrzut między ziarnami'], 'muted')}`,
    ),
    notes:
      'Pamięć: gdy stan nóg widać tylko na początku epizodu, GRU z 60 jednostkami stoi na ok. 0,45, LSTM i większy GRU dochodzą do ok. 0,8. Ograniczenia mówimy sami. Następny krok: connectome MaleCNS.',
  },

  // ============================================================ Wojtek
  {
    id: 'w-start',
    section: 'wojtek',
    layout: 'divider',
    title: 'OpenGL',
    body: `<p class="sub">Wojciech</p>`,
  },
  {
    id: 'w-mine',
    section: 'wojtek',
    title: 'Co mam',
    body: ul(
      [
        'okno, pętla renderowania',
        'kamera: WASD + mysz',
        'tekstury, mapy specular',
        'Phong: punktowe, kierunkowe, reflektor',
        'modele glTF',
        'mucha',
      ],
      'check',
    ),
  },
  {
    id: 'w-opengl',
    section: 'wojtek',
    title: 'Czym jest OpenGL',
    body: `<p class="lead">Program mówi karcie graficznej, <b>co narysować</b>.</p>
    ${cols(
      fig('mesh_dolphin.png', `Chrschn · domena publiczna · ${COMMONS}`),
      `<p class="lead small">Karta rysuje <b>trójkąty</b>.<br />Wszystko inne składa się z nich.</p>`,
    )}`,
    notes:
      'OpenGL to nie program ani biblioteka z kodem, tylko specyfikacja: lista funkcji, które sterownik karty graficznej obiecuje obsłużyć. Wywołujemy je z C++. Karta graficzna umie szybko rysować trójkąty, miliony na sekundę; każdy model, także mucha, to siatka trójkątów. Co klatkę (~60 razy na sekundę) czyścimy ekran, rysujemy wszystko od nowa i pokazujemy gotowy obraz.',
  },
  {
    id: 'w-pipeline',
    section: 'wojtek',
    title: 'Potok graficzny',
    body: fig('pipeline_logl.png', 'Joey de Vries · LearnOpenGL · CC BY-NC 4.0', 'full'),
    notes:
      'Niebieskie etapy piszemy sami (shadery; geometry shadera nie używamy), szare robi sprzęt. Rasteryzacja: sprzęt sprawdza, które piksele pokrywa trójkąt, i dla każdego tworzy fragment. Na końcu test głębi i blending.',
  },
  {
    id: 'w-normals',
    section: 'wojtek',
    title: 'Normalne',
    body: fig('normals.png', `Chetvorno · CC0 · ${COMMONS}`, 'hero'),
    notes:
      'Normalna musi zostać prostopadła do powierzchni po transformacji. Przy nierównej skali zwykła macierz model ją psuje; odwrotność transponowana nie. Przykład: rozciągnięcie x×2, punkt na 45°: M·n = (2,1) już nie jest prostopadłe, (M⁻¹)ᵀ·n = (0,5, 1) jest. Mucha w pliku jest obrócona o −90°, bez tego światło padało z złej strony.',
  },
  {
    id: 'w-vertices',
    section: 'wojtek',
    title: 'Wierzchołki: VBO i VAO',
    body: vertexData(),
    notes:
      'To są prawdziwe floaty wierzchołka podłogi w VBO. VAO mówi, jak je czytać: atrybut 0 to 3 floaty od bajtu 0, co 44 bajty, i tak dalej; location łączy atrybut ze zmienną in w shaderze. EBO (indeksy) pozwala użyć wierzchołka w wielu trójkątach: kwadrat to 4 wierzchołki zamiast 6.',
  },
  {
    id: 'w-shaders',
    section: 'wojtek',
    title: 'Shadery',
    body: cols(
      fig('barycentric.png', `RokerHRO · domena publiczna · ${COMMONS}`),
      `<div class="rules">
        <div class="rule"><h3>Vertex shader</h3><p>raz na wierzchołek: <b>gdzie</b> jest na ekranie</p></div>
        <div class="rule"><h3>Fragment shader</h3><p>raz na piksel: <b>jaki</b> ma kolor</p></div>
      </div>`,
    ),
    notes:
      'Vertex shader raz na wierzchołek, fragment shader raz na piksel. Wyjścia vertex shadera są interpolowane po trójkącie: trzy kolory w rogach dają taki gradient. Uniformy to parametry z C++, stałe dla całego rysowania.',
  },
  {
    id: 'w-mvp',
    section: 'wojtek',
    title: 'Model · widok · projekcja',
    body: `${coordSpaces()}<p class="formula sm center-f">gl_Position = P · V · M · v</p>`,
    notes:
      'Działa od prawej: najpierw model. View = lookAt = odwrotność macierzy kamery: kamera w zerze, patrzy w −z. Projekcja ściska ostrosłup w sześcian −1..1; dzielenie przez −z (odległość od kamery) daje perspektywę: dalsze rzeczy są mniejsze.',
  },
  {
    id: 'w-camera',
    section: 'wojtek',
    title: 'Kamera',
    body: camDemo(),
    notes: 'Przeciągnij myszą: jak w aplikacji, ruch w poziomie zmienia yaw, w pionie pitch (ograniczony do ±89°). Kierunek liczymy z kątów trygonometrią sferyczną, potem glm::lookAt(Position, Position + Orientation, Up) daje macierz widoku.',
  },
  {
    id: 'w-depth',
    section: 'wojtek',
    title: 'Bufor głębi',
    body: fig('zbuffer.png', `-Zeus- · CC BY-SA 3.0 · ${COMMONS}`, 'full'),
    notes: 'Każdy piksel pamięta odległość tego, co już narysowano. Bliższy fragment wygrywa, niezależnie od kolejności rysowania.',
  },
  {
    id: 'w-textures',
    section: 'wojtek',
    title: 'Tekstury',
    body: cols(
      fig('texture_mapping.png', `Asier03 · CC BY-SA 4.0 · ${COMMONS}`),
      `<div class="texpair">${fig('planks.jpg', 'kolor')}${fig('planks_spec.jpg', 'mapa specular: co błyszczy')}</div>`,
    ),
    notes:
      'UV na wierzchołku wskazuje punkt na obrazku. Piksele idą do GPU raz. sampler2D w shaderze to numer jednostki tekstury. Filtrowanie min/mag, mipmapy, zawijanie REPEAT/CLAMP. Druga tekstura, mapa specular, mówi, co błyszczy.',
  },
  {
    id: 'w-phong',
    section: 'wojtek',
    title: 'Oświetlenie Phonga',
    body: `${fig('phong.png', `Brad Smith · CC BY-SA 3.0 · ${COMMONS}`, 'wide')}
    <p class="formula center-f">kolor = tekstura × światło × (ambient + diffuse) + specular</p>`,
    notes:
      'Ambient: stałe minimum. Diffuse: cosinus kąta między normalną a kierunkiem do światła. Specular: odbicie w stronę kamery, potęga decyduje o wielkości błysku.',
  },
  {
    id: 'w-lights',
    section: 'wojtek',
    title: 'Rodzaje światła',
    body: trio([
      ['Punktowe', 'jak żarówka: słabnie z odległością', LIGHT_ART.point],
      ['Kierunkowe', 'jak słońce: wszędzie ten sam kierunek', LIGHT_ART.directional],
      ['Reflektor', 'jak latarka: stożek z miękką krawędzią', LIGHT_ART.spot],
    ]),
    notes: 'Punktowe słabnie z odległością, kierunkowe to słońce, reflektor to stożek z miękką krawędzią. W scenie reflektor krąży wokół muchy i zawsze w nią celuje.',
  },
  {
    id: 'w-gltf',
    section: 'wojtek',
    title: 'Modele: glTF',
    body: `${fig('gltf_objects.svg', 'Khronos Group · specyfikacja glTF 2.0', 'svg-big')}
    <p class="plain center-f"><code>.gltf</code> opis (JSON) · <code>.bin</code> wierzchołki i indeksy · węzły tworzą drzewo</p>`,
    notes:
      '.gltf to JSON, .bin to surowe dane. Węzły tworzą drzewo: świat węzła = rodzic · lokalna macierz. Prymityw ma materiał, materiał teksturę, tekstura obrazek. Parsowanie: tinygltf; jeden Mesh na prymityw.',
  },
  {
    id: 'w-fly',
    section: 'wojtek',
    title: 'Mucha',
    body: fig('fly_ours.png', 'nasza mucha: przerobiony model „Fly” (Kohyzazi, CC0)', 'hero'),
    notes: '3 prymitywy (ciało, oczy, skrzydła), każdy z własnym materiałem; ok. 4 000 wierzchołków, ok. 3 200 trójkątów.',
  },

  // ============================================================ demo
  {
    id: 'demo',
    section: 'demo',
    layout: 'divider',
    title: 'Demo',
    body: `<div class="keys">
        <span><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> ruch</span>
        <span><kbd>spacja</kbd> / <kbd>ctrl</kbd> góra / dół</span>
        <span><kbd>shift</kbd> szybciej</span>
        <span><kbd>LPM</kbd> + mysz</span>
      </div>`,
    notes: 'Przełącz na okno aplikacji (cmd+tab, ./run.sh w ~/Developer/mucha).',
  },
  {
    id: 'end',
    section: 'demo',
    layout: 'title',
    title: 'Pytania?',
    body: `<div class="who2">
        <div><b>Patryk</b><span>model</span></div>
        <div><b>Wojciech</b><span>wizualizacja</span></div>
      </div>`,
  },
];
