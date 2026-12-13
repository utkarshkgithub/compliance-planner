// Generates the hand-drawn (Excalidraw-style) architecture diagram as an SVG string.
const rough = require('roughjs/bundled/rough.cjs.js');
const adv = require('./adv.json');
const gen = rough.generator();
const INK = '#1e1e1e';
let seed = 11;
const out = [];
const warn = [];

const width = (s, size) => [...s].reduce((a, c) => a + (adv[c] ?? 0.6), 0) * size;
function draw(d, dashed) {
  for (const p of gen.toPaths(d)) {
    out.push(`<path d="${p.d}" fill="none" stroke="${INK}" stroke-width="1.25" stroke-linecap="round"${dashed ? ' stroke-dasharray="5 4"' : ''}/>`);
  }
}
const opts = (extra = {}) => ({ roughness: 0.9, bowing: 0.8, seed: seed++, stroke: INK, disableMultiStroke: false, ...extra });
function text(s, x, y, size, anchor = 'middle', fill = INK) {
  out.push(`<text x="${x}" y="${y}" font-family="Virgil" font-size="${size}" fill="${fill}" text-anchor="${anchor}">${s.replace(/&/g, '&amp;')}</text>`);
}
function label(title, subs, cx, top, h, maxw) {
  const T = 12.5, S = 9.6, lines = 1 + subs.length;
  const block = T + subs.length * (S + 3.2);
  let y = top + (h - block) / 2 + T - 2;
  if (width(title, T) > maxw) warn.push(`title too wide: ${title} ${width(title, T).toFixed(0)} > ${maxw}`);
  text(title, cx, y.toFixed(1), T);
  for (const s of subs) {
    y += S + 3.2;
    if (width(s, S) > maxw) warn.push(`sub too wide: ${s} ${width(s, S).toFixed(0)} > ${maxw}`);
    text(s, cx, y.toFixed(1), S, 'middle', '#3a3a3a');
  }
}
function box(x, y, w, h, title, subs, { dashed = false, r = 9 } = {}) {
  const d = `M${x + r},${y} L${x + w - r},${y} Q${x + w},${y} ${x + w},${y + r} L${x + w},${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} L${x + r},${y + h} Q${x},${y + h} ${x},${y + h - r} L${x},${y + r} Q${x},${y} ${x + r},${y} Z`;
  draw(gen.path(d, opts({ disableMultiStroke: dashed })), dashed);
  label(title, subs, x + w / 2, y, h, w - 8);
}
function circle(cx, cy, rx, ry, title, subs) {
  draw(gen.ellipse(cx, cy, rx * 2, ry * 2, opts()));
  label(title, subs, cx, cy - ry, ry * 2, rx * 2 - 14);
}
function head(x, y, ang) {
  for (const a of [ang + 2.65, ang - 2.65]) {
    draw(gen.line(x, y, x + 6 * Math.cos(a), y + 6 * Math.sin(a), opts({ roughness: 0.4 })));
  }
}
function arrow(x1, y1, x2, y2, { dashed = false, both = false } = {}) {
  draw(gen.line(x1, y1, x2, y2, opts({ roughness: 0.6, disableMultiStroke: dashed })), dashed);
  const ang = Math.atan2(y2 - y1, x2 - x1);
  head(x2, y2, ang);
  if (both) head(x1, y1, ang + Math.PI);
}

// offline preparation (dashed)
box(4, 6, 92, 44, '16 documents', ['PDF + Word'], { dashed: true });
arrow(98, 28, 114, 28, { dashed: true });
box(116, 6, 174, 44, 'Ingest', ['text, OCR, footnotes, redline'], { dashed: true });
arrow(292, 28, 308, 28, { dashed: true });
box(310, 6, 150, 44, 'Search index', ['BM25 + embeddings'], { r: 22 });
arrow(385, 52, 385, 95);
text('passages in force only', 392, 78, 9.6, 'start', '#3a3a3a');
arrow(462, 34, 628, 95, { dashed: true });
text('settle open questions', 560, 56, 9.6, 'start', '#3a3a3a');

// request path
box(4, 98, 76, 46, 'Developer', ['client library']);
arrow(83, 121, 100, 121, { both: true });
box(103, 98, 78, 46, 'API server', ['POST /v1/plan']);
arrow(184, 121, 203, 121, { both: true });
text('returns plan, not allowed, open questions;', 4, 161, 9.2, 'start', '#3a3a3a');
text('plan and not-allowed cite document, page, quote', 4, 173, 9.2, 'start', '#3a3a3a');

box(206, 98, 110, 46, '1 Understand', ['LLM, up to 6 queries']);
arrow(318, 121, 328, 121);
box(330, 98, 110, 46, '2 Retrieve', ['keyword + meaning']);
arrow(442, 121, 452, 121);
box(454, 98, 110, 46, '3 Draft', ['LLM, cites labels']);
arrow(566, 121, 576, 121);
box(578, 98, 110, 46, '4 Verify', ['quotes, claims,', 'open questions']);

// gateway
arrow(261, 146, 261, 189);
arrow(509, 146, 509, 189);
arrow(590, 146, 590, 189);
text('model calls', 268, 172, 9.6, 'start', '#3a3a3a');
box(206, 192, 387, 50, 'LLM gateway: one door for every model call', ['rate limits, retries, timeout, fallback, cost reserve/settle']);
arrow(596, 217, 614, 217, { both: true });
circle(657, 217, 40, 28, 'Model', ['providers']);

// optimizer (dashed)
box(4, 188, 180, 58, 'Optimizer + eval', ['29 scenarios, fixed judge, $ cap', 'writes model per step'], { dashed: true });
arrow(186, 217, 203, 217, { dashed: true });

if (warn.length) console.error(warn.join('\n'));
process.stdout.write(`<svg viewBox="0 0 700 252" xmlns="http://www.w3.org/2000/svg">\n${out.join('\n')}\n</svg>`);
