import { fetchWeights } from '../engine/weights.js';
import { Transformer } from '../engine/transformer.js';
import { mulberry32 } from '../engine/rng.js';
import { drawHeat, repaintHeatmaps } from '../ui/heat.js?v=10';
import { fit, keepDrawn, mono } from '../ui/plot.js?v=10';
import { tokens, hexToRgb, withAlpha, onThemeChange } from '../ui/theme.js?v=10';
import { Bars } from '../ui/bars.js?v=10';
import { nucleus, argmax, rankOf, keptCount } from './sampling.js?v=10';
import { CLICK, touch, segButton, showLoadError } from '../ui/controls.js?v=10';
import { parseLink, buildLink, copyLink } from '../ui/link.js?v=10';
import { bindKeys } from '../ui/keys.js?v=10';

const $ = (id) => document.getElementById(id);
const show = (ch) => (ch === '\n' ? '¶' : ch === ' ' ? '␣' : ch);
const percent = (p) => `${(p * 100).toFixed(1)}%`;
const number = (v, places = 3) => v.toFixed(places).replace('-', '−');

const MEAN = -1;               // head picker value for "average of this layer's heads"
const FALLBACK_PROMPT = 'ROMEO:';

// what a shared link carries: the prompt, the sampling dials, the seed and how
// many tokens to regrow with them
const LINK = {
    prompt: { text: 64 },
    temp: { num: [0.2, 1.6] },
    topk: { oneOf: ['0', '5', '10', '20'] },
    topp: { oneOf: ['0', '0.95', '0.9', '0.8'] },
    greedy: { oneOf: ['1'] },
    seed: { int: [1, 999999] },
    n: { int: [0, 400] },
};

const state = {
    model: null,
    tokens: [],        // full generated sequence (token ids)
    promptLen: 0,
    fwd: null,         // capture for the current context window
    layer: 1,
    head: 0,           // head index, or MEAN
    selected: 0,       // selected position within the window
    pair: null,        // [row, col] in the matrix
    playing: false,
    speed: 4,
    lastStep: 0,
    temperature: 0.8,
    topK: 10,
    topP: 0,           // 0 = off
    greedy: false,
    lastProbs: null,   // the distribution the bars are showing
    lastLogits: null,  // raw logits behind it, before temperature
    sampled: null,     // token drawn from lastProbs, or null if nothing was drawn from it
    attnCache: null,
    seed: 0,           // every reset draws a new one; a link carries it
    rand: null,
    pca: null,
};

let nextBars = null;
let highlightEmb = () => {};   // assigned by buildEmbMap
let redrawEmb = () => {};      // assigned by buildEmbMap
let redrawCos = () => {};      // assigned by buildCosExplorer

// The vocabulary contains "&" and "'", so page text is built from nodes
// rather than innerHTML.
function bold(text) {
    const b = document.createElement('b');
    b.textContent = text;
    return b;
}

function setLine(el, parts) {
    el.textContent = '';
    for (const part of parts) {
        el.append(typeof part === 'string' ? document.createTextNode(part) : part);
    }
}

// ---------- boot ----------
(async function boot() {
    const fill = $('load-fill');
    const text = $('load-text');
    try {
        const w = await fetchWeights('./data/weights/transformer-ref.bin', (got, total) => {
            const pct = total ? Math.round((got / total) * 100) : 0;
            fill.style.width = `${pct}%`;
            text.textContent = `Loading the model, ${pct}%`;
        });
        state.model = new Transformer(w);
        state.valLoss = w.meta.valLoss;
        state.size = Object.values(w.tensors).reduce((n, t) => n + t.data.length, 0);
    } catch (err) {
        showLoadError(text, err);
        throw err;
    }
    $('loader').classList.add('done');
    $('net-status').textContent = `${state.size.toLocaleString('en-US')} parameters in ${state.model.nLayer} layers of `
        + `${state.model.nHead} heads. Validation loss ${state.valLoss}.`;

    nextBars = new Bars($('next-bars'), Array(10).fill(''));
    buildHeadPicker();
    computePca();
    buildEmbMap();
    buildCosExplorer();
    const link = readLinkState();
    resetText(link.seed);
    keepDrawn($('attn-matrix'), renderAttn);
    keepDrawn($('chips'), drawArcs);
    requestAnimationFrame(loop);
    if (link.n) regrow(link.n);
})();

// A shared link grows the same tokens from the same seed. 400 of them take
// seconds, so the page gets a turn in between and shows how far it is.
async function regrow(n) {
    const mine = state.tokens;      // a reset starts another list
    let since = performance.now();
    while (mine.length < state.promptLen + n) {
        advance();
        if (performance.now() - since < 30) continue;
        renderText();
        await new Promise(requestAnimationFrame);
        if (state.tokens !== mine || state.playing) return;
        since = performance.now();
    }
    refresh(true);
}

// ---------- shareable settings ----------
function readLinkState() {
    const got = parseLink(location.hash, LINK);
    if (got.prompt != null) {
        $('prompt').value = got.prompt;
        syncPreset();
    }
    if (got.temp != null) {
        state.temperature = got.temp;
        $('temp').value = String(got.temp);
        $('temp-out').textContent = got.temp.toFixed(1);
    }
    if (got.topk) {
        state.topK = parseInt(got.topk, 10);
        $('topk').value = got.topk;
    }
    if (got.topp) {
        state.topP = parseFloat(got.topp);
        $('topp').value = got.topp;
    }
    if (got.greedy) setGreedy(true);
    return got;
}

function linkHash() {
    const v = {
        prompt: $('prompt').value,
        temp: state.temperature.toFixed(1),
        topk: String(state.topK),
        topp: String(state.topP),
        seed: String(state.seed),
        n: String(Math.min(400, state.tokens.length - state.promptLen)),
    };
    if (state.greedy) v.greedy = '1';
    return buildLink(v);
}

// ---------- generation ----------
function resetText(seed = null) {
    const m = state.model;
    if (!m) return;
    state.seed = seed || 1 + Math.floor(Math.random() * 999999);
    state.rand = mulberry32(state.seed);
    const typed = [...$('prompt').value];
    let tokens = m.encode($('prompt').value);
    const note = $('prompt-note');
    note.textContent = '';
    if (tokens.length === 0) {
        tokens = m.encode(FALLBACK_PROMPT);
        note.textContent = typed.length === 0
            ? `The prompt is empty, so it starts from ${FALLBACK_PROMPT}`
            : `The model knows none of those characters, so it starts from ${FALLBACK_PROMPT}`;
    } else if (tokens.length < typed.length) {
        const dropped = typed.length - tokens.length;
        note.textContent = `${dropped} ${dropped === 1 ? 'character was' : 'characters were'} left out. The model only knows ${m.vocab}.`;
    }
    state.tokens = tokens;
    state.promptLen = tokens.length;
    setPlaying(false);
    refresh(false);
}

function setPlaying(on) {
    state.playing = on;
    $('autoplay').textContent = on ? 'Pause' : 'Generate';
}

// One forward pass, shaped by the current controls. Greedy ignores
// temperature, top-k and top-p, since none of them can move which score is
// largest, so the bars then show the model's own distribution.
function distribution() {
    const m = state.model;
    const ctx = state.tokens.slice(-m.block);
    const { probs, logits, fwd } = m.nextDistribution(
        ctx,
        state.greedy ? 1 : state.temperature,
        state.greedy ? 0 : state.topK
    );
    return { probs: state.greedy ? probs : nucleus(probs, state.topP), logits, fwd };
}

// sample one token into the sequence without drawing anything
function advance() {
    const { probs, logits, fwd } = distribution();
    const tok = state.greedy ? argmax(probs) : state.model.sample(probs, state.rand);
    state.tokens.push(tok);
    state.fwd = fwd;
    state.lastProbs = probs;
    state.lastLogits = logits;
    state.sampled = tok;
}

function stepToken() {
    if (!state.model || !state.tokens.length) return;
    advance();
    refresh(true);
}

function refresh(fromStep) {
    if (!state.model || !state.tokens.length) return;
    if (!fromStep) {
        const { probs, logits, fwd } = distribution();
        state.fwd = fwd;
        state.lastProbs = probs;
        state.lastLogits = logits;
        state.sampled = null;   // these bars produced nothing yet
    }
    state.pair = null;
    setSelected(state.fwd.T - 1);
    renderText();
    renderContextUse();
    renderChips();
    renderNextBars();
    renderAttn();
    renderTiles();
    renderPair();
}

// the selected position drives the arcs, the tiles, and the ring on the map
function setSelected(i) {
    state.selected = i;
    highlightEmb(state.fwd.tokens[i]);
}

function renderContextUse() {
    const m = state.model;
    const used = Math.min(state.tokens.length, m.block);
    $('ctx-use').textContent = `The model is looking at ${used} ${used === 1 ? 'character' : 'characters'}.`;
}

function renderText() {
    const box = $('gen-text');
    const full = state.model.decode(state.tokens);
    const part = (text, name) => {
        const s = document.createElement('span');
        s.className = name;
        s.textContent = text;
        return s;
    };
    box.replaceChildren(part(full.slice(0, state.promptLen), 'prompt'));
    if (state.tokens.length > state.promptLen) {
        // mark the character that was just sampled; a line break has no body to mark
        const last = full.slice(-1);
        box.append(full.slice(state.promptLen, -1), last === '\n' ? '\n' : part(last, 'fresh'));
    }
    box.scrollTop = box.scrollHeight;
}

function renderChips() {
    const box = $('chips');
    box.textContent = '';
    const win = state.fwd.tokens;
    win.forEach((t, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'chip-t';
        b.textContent = show(state.model.chars[t]);
        b.title = `Position ${i + 1}, token ${t}`;
        b.addEventListener('click', () => {
            setSelected(i);
            markChip();
            renderAttn();
            renderTiles();
        });
        box.append(b);
    });
    markChip();
    // the newest character sits at the right end
    const strip = $('strip');
    strip.scrollLeft = strip.scrollWidth;
}

function markChip() {
    [...$('chips').children].forEach((c, i) => {
        c.classList.toggle('is-sel', i === state.selected);
        c.setAttribute('aria-pressed', String(i === state.selected));
    });
}

function renderNextBars() {
    const m = state.model;
    const probs = state.lastProbs;
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 10);
    nextBars.setLabels(order.map((i) => show(m.chars[i])));
    nextBars.update(order.map((i) => probs[i]), 0);

    // every number below is read out of the arrays the bars were drawn from
    const note = $('sample-note');
    const kept = keptCount(probs);
    if (state.sampled === null) {
        const top = order[0];
        setLine(note, state.greedy
            ? ['It will take ', bold(show(m.chars[top])), ', the likeliest.']
            : [`One of these ${kept} will be drawn, most likely `, bold(show(m.chars[top])), '.']);
        return;
    }
    const tok = state.sampled;
    setLine(note, [
        state.greedy ? 'It took ' : 'It drew ',
        bold(show(m.chars[tok])),
        state.greedy ? ', the likeliest, at ' : `, number ${rankOf(probs, tok)} of the ${kept} left, at `,
        bold(percent(probs[tok])),
        `. Its raw score was ${number(state.lastLogits[tok], 2)}.`,
    ]);
}

// ---------- attention rendering ----------
function buildHeadPicker() {
    const box = $('head-pick');
    box.textContent = '';
    for (let l = 0; l < state.model.nLayer; l++) {
        const row = document.createElement('div');
        row.className = 'seg';
        const name = document.createElement('span');
        name.textContent = `Layer ${l + 1}`;
        row.append(name);
        const add = (text, title, head) => {
            const b = segButton(box, text, l === state.layer && head === state.head, () => {
                state.layer = l;
                state.head = head;
                renderAttn();
                renderPair();
                renderTiles();
            });
            b.title = title;
            b.setAttribute('aria-label', title);
            row.append(b);
        };
        for (let h = 0; h < state.model.nHead; h++) add(`Head ${h + 1}`, `Layer ${l + 1}, head ${h + 1}`, h);
        add('Mean', `Layer ${l + 1}, average of its heads`, MEAN);
        box.append(row);
    }
}

// The T×T map the matrix and the arcs both draw: one head's captured
// probabilities, or the true cell-by-cell average over the layer's heads.
// Rows of the average still sum to 1, since every row averaged does.
function attnProbs() {
    const cache = state.attnCache;
    if (cache && cache.fwd === state.fwd && cache.layer === state.layer && cache.head === state.head) {
        return cache.probs;
    }
    const heads = state.fwd.layers[state.layer].heads;
    let probs;
    if (state.head === MEAN) {
        const n = state.fwd.T * state.fwd.T;
        probs = new Float32Array(n);
        for (const head of heads) {
            for (let i = 0; i < n; i++) probs[i] += head.probs[i];
        }
        for (let i = 0; i < n; i++) probs[i] /= heads.length;
    } else {
        probs = heads[state.head].probs;
    }
    state.attnCache = { fwd: state.fwd, layer: state.layer, head: state.head, probs };
    return probs;
}

function renderAttn() {
    if (!state.fwd) return;
    const T = state.fwd.T;
    const probs = attnProbs();
    const c = fit($('attn-matrix'));
    drawArcs();
    if (!c) return;
    const { ctx, w } = c;
    const off = document.createElement('canvas');
    off.width = T;
    off.height = T;
    const octx = off.getContext('2d');
    const img = octx.createImageData(T, T);
    const t = tokens();
    const bg = hexToRgb(t.bg);
    const ink = hexToRgb(t.ink);
    let k = 0;
    for (let i = 0; i < T; i++) {
        for (let j = 0; j < T; j++) {
            const v = Math.min(1, probs[i * T + j] * 2.2);
            img.data[k++] = bg[0] + (ink[0] - bg[0]) * v;
            img.data[k++] = bg[1] + (ink[1] - bg[1]) * v;
            img.data[k++] = bg[2] + (ink[2] - bg[2]) * v;
            img.data[k++] = 255;
        }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, w, w);

    // the edge of the masked half, and the selected row up to it
    const cell = w / T;
    ctx.strokeStyle = t.border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cell, 0);
    for (let i = 1; i < T; i++) {
        ctx.lineTo(i * cell, i * cell);
        ctx.lineTo((i + 1) * cell, i * cell);
    }
    ctx.stroke();
    ctx.strokeStyle = withAlpha(t.mark, 0.8);
    ctx.strokeRect(0.5, state.selected * cell, (state.selected + 1) * cell, cell);
    if (state.pair) {
        ctx.strokeStyle = t.mark;
        ctx.lineWidth = 2;
        ctx.strokeRect(state.pair[1] * cell, state.pair[0] * cell, cell, cell);
    }
}

function drawArcs() {
    const canvas = $('arcs');
    const chips = [...$('chips').children];
    if (!state.fwd || !chips.length) return;
    canvas.style.width = `${$('chips').offsetWidth}px`;
    const c = fit(canvas);
    if (!c) return;
    const { ctx, h } = c;

    const T = state.fwd.T;
    const probs = attnProbs();
    const src = state.selected;
    const left = $('chips').offsetLeft;
    const centers = chips.map((el) => el.offsetLeft - left + el.offsetWidth / 2);
    const y = h - 3;
    const blue = tokens().mark;

    const entries = [];
    for (let j = 0; j <= src; j++) entries.push([j, probs[src * T + j]]);
    entries.sort((a, b) => b[1] - a[1]);
    for (const [j, p] of entries.slice(0, 8)) {
        if (p < 0.01 || j === src) continue;
        const x0 = centers[src];
        const x1 = centers[j];
        const lift = Math.min(h - 8, 14 + Math.abs(x0 - x1) * 0.18);
        ctx.strokeStyle = blue;
        ctx.globalAlpha = 0.25 + 0.7 * Math.min(1, p * 1.6);
        ctx.lineWidth = 0.8 + 5 * p;
        ctx.beginPath();
        ctx.ellipse((x0 + x1) / 2, y, Math.abs(x0 - x1) / 2, lift, 0, Math.PI, Math.PI * 2);
        ctx.stroke();
    }
    ctx.globalAlpha = 1;
    // self-attention dot
    ctx.fillStyle = blue;
    ctx.globalAlpha = 0.3 + 0.7 * Math.min(1, probs[src * T + src] * 1.6);
    ctx.beginPath();
    ctx.arc(centers[src], y - 4, 3.4, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
}

// a finger picks when it taps or slides sideways, not when it lands to scroll the page
$('attn-matrix').addEventListener(touch ? 'click' : 'pointerdown', pickCell);
if (touch) $('attn-matrix').addEventListener('pointermove', pickCell);
function pickCell(e) {
    if (!state.fwd) return;
    const T = state.fwd.T;
    const r = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - r.left) / r.width) * T);
    const row = Math.floor(((e.clientY - r.top) / r.height) * T);
    if (row < 0 || col < 0 || row >= T || col > row) return; // causal mask: the future is not an option
    if (e.type === 'pointermove' && state.pair && state.pair[0] === row && state.pair[1] === col) return;
    pickPair(row, col);
}

// arrow keys walk the cells of the triangle, never into the masked future
$('attn-matrix').addEventListener('keydown', (e) => {
    if (!state.fwd) return;
    const moves = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
    const move = moves[e.key];
    if (!move) return;
    e.preventDefault();
    const T = state.fwd.T;
    const [row0, col0] = state.pair || [state.selected, state.selected];
    const row = Math.max(0, Math.min(T - 1, row0 + move[0]));
    const col = Math.max(0, Math.min(row, col0 + move[1]));
    pickPair(row, col);
});

function pickPair(row, col) {
    state.pair = [row, col];
    setSelected(row);
    markChip();
    renderAttn();
    renderTiles();
    renderPair();
}

function renderPair() {
    const box = $('pair-arith');
    if (!state.pair || !state.fwd) {
        box.textContent = `${CLICK} a cell of the matrix to see how its share comes about.`;
        return;
    }
    const [row, col] = state.pair;
    const T = state.fwd.T;
    const cell = row * T + col;
    const heads = state.fwd.layers[state.layer].heads;
    const chars = state.model.chars;
    const rowCh = show(chars[state.fwd.tokens[row]]);
    const colCh = show(chars[state.fwd.tokens[col]]);
    const who = [`Character ${row + 1}, “`, bold(rowCh), `”, looks at character ${col + 1}, “`, bold(colCh), '”. '];

    if (state.head === MEAN) {
        // averaged softmaxes have no single q·k, so show the heads instead
        setLine(box, [
            ...who,
            'It gives it ', bold(percent(attnProbs()[cell])), ` of its attention on average: ${
                heads.map((h) => percent(h.probs[cell])).join(', ')} in the four heads. Pick a single head for the score behind it.`,
        ]);
        return;
    }
    const head = heads[state.head];
    const variable = (text) => {
        const i = document.createElement('i');
        i.textContent = text;
        return i;
    };
    setLine(box, [
        ...who,
        'The score is ', variable('q'), ' · ', variable('k'), ` / √${state.model.d / state.model.nHead} = `,
        bold(number(head.scores[cell])),
        '. After softmax over the row that is ',
        bold(percent(head.probs[cell])),
        ' of its attention.',
    ]);
}

function renderTiles() {
    if (!state.fwd) return;
    const d = state.model.d;
    const i = state.selected;
    drawHeat($('tile-tok'), state.fwd.tokEmb.subarray(i * d, (i + 1) * d), 8, 8, { signed: true });
    drawHeat($('tile-pos'), state.fwd.posEmb.subarray(i * d, (i + 1) * d), 8, 8, { signed: true });
    const mlp = state.fwd.layers[state.layer].mlpAct;
    drawHeat($('tile-mlp'), mlp.subarray(i * 4 * d, i * 4 * d + 256), 16, 16, { signed: true });
}

// ---------- embedding map (PCA) ----------
function computePca() {
    const m = state.model;
    const V = m.vocab;
    const d = m.d;
    const emb = m.t.tok_emb.data;
    const mean = new Float64Array(d);
    for (let v = 0; v < V; v++) for (let c = 0; c < d; c++) mean[c] += emb[v * d + c] / V;
    const X = new Float64Array(V * d);
    for (let v = 0; v < V; v++) for (let c = 0; c < d; c++) X[v * d + c] = emb[v * d + c] - mean[c];

    const cov = new Float64Array(d * d);
    for (let v = 0; v < V; v++) {
        for (let a = 0; a < d; a++) {
            const xa = X[v * d + a];
            if (xa === 0) continue;
            for (let b = 0; b < d; b++) cov[a * d + b] += xa * X[v * d + b];
        }
    }
    const power = (deflate) => {
        let vec = new Float64Array(d).fill(1 / Math.sqrt(d));
        for (let it = 0; it < 80; it++) {
            const next = new Float64Array(d);
            for (let a = 0; a < d; a++) {
                let s = 0;
                for (let b = 0; b < d; b++) s += cov[a * d + b] * vec[b];
                next[a] = s;
            }
            if (deflate) {
                let dot = 0;
                for (let c = 0; c < d; c++) dot += next[c] * deflate[c];
                for (let c = 0; c < d; c++) next[c] -= dot * deflate[c];
            }
            let norm = 0;
            for (const x of next) norm += x * x;
            norm = Math.sqrt(norm) || 1;
            for (let c = 0; c < d; c++) next[c] /= norm;
            vec = next;
        }
        return vec;
    };
    const v1 = power(null);
    const v2 = power(v1);
    const coords = [];
    for (let v = 0; v < V; v++) {
        let x = 0;
        let y = 0;
        for (let c = 0; c < d; c++) {
            x += X[v * d + c] * v1[c];
            y += X[v * d + c] * v2[c];
        }
        coords.push([x, y]);
    }
    state.pca = coords;
}

function buildEmbMap() {
    const canvas = $('emb-map');
    const m = state.model;
    let hover = -1;
    let marked = -1;      // token ringed by the chip / matrix selection

    const project = () => {
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        const xs = state.pca.map((p) => p[0]);
        const ys = state.pca.map((p) => p[1]);
        const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
        // one scale for both directions, or the distances would lie; the
        // bottom strip is for the list of neighbors
        const scale = Math.min((w - 48) / (x1 - x0), (h - 84) / (y1 - y0));
        return {
            sx: (x) => w / 2 + (x - (x0 + x1) / 2) * scale,
            sy: (y) => (h - 36) / 2 - (y - (y0 + y1) / 2) * scale,
        };
    };

    const draw = () => {
        const c = fit(canvas);
        if (!c) return;
        const { ctx, w, h } = c;
        const { sx, sy } = project();
        const t = tokens();

        if (marked >= 0) {
            ctx.strokeStyle = t.mark;
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.arc(sx(state.pca[marked][0]), sy(state.pca[marked][1]), 13, 0, Math.PI * 2);
            ctx.stroke();
        }

        ctx.font = mono(20);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        state.pca.forEach(([x, y], v) => {
            const ch = m.chars[v];
            ctx.fillStyle = v === hover || v === marked ? t.ink
                : /[a-z]/.test(ch) ? t.lower
                : /[A-Z]/.test(ch) ? t.ok
                : /[0-9]/.test(ch) ? t.gold
                : t.muted;
            ctx.fillText(show(ch), sx(x), sy(y));
        });

        if (hover >= 0) {
            // nearest neighbors by true 64-d cosine
            const sims = [];
            for (let v = 0; v < m.vocab; v++) {
                if (v !== hover) sims.push([v, cosine(m, hover, v)]);
            }
            sims.sort((a, b) => b[1] - a[1]);
            ctx.textAlign = 'left';
            ctx.textBaseline = 'alphabetic';
            let x = 12;
            const write = (text, font, color) => {
                ctx.font = font;
                ctx.fillStyle = color;
                ctx.fillText(text, x, h - 12);
                x += ctx.measureText(text).width;
            };
            write('Nearest to ', mono(12), t.muted);
            write(show(m.chars[hover]), mono(19), t.textBright);
            write(':', mono(12), t.muted);
            for (const [v, sim] of sims.slice(0, 5)) {
                if (x + 58 > w) break; // a phone has room for three or four
                x += 9;
                write(`${show(m.chars[v])} `, mono(19), t.textBright);
                write(number(sim, 2), mono(12), t.muted);
            }
        }
    };

    highlightEmb = (token) => {
        if (token === marked) return;
        marked = token;
        draw();
    };

    const onPoint = (e) => {
        const r = canvas.getBoundingClientRect();
        const px = e.clientX - r.left;
        const py = e.clientY - r.top;
        const { sx, sy } = project();
        let best = -1;
        let bestD = 400;
        state.pca.forEach(([x, y], v) => {
            const dx = sx(x) - px;
            const dy = sy(y) - py;
            const dd = dx * dx + dy * dy;
            if (dd < bestD) { bestD = dd; best = v; }
        });
        if (best !== hover) { hover = best; draw(); }
    };
    canvas.addEventListener('pointermove', onPoint);
    canvas.addEventListener('pointerdown', onPoint);
    // a finger lifts right after it lands: its neighbors stay until the next tap
    canvas.addEventListener('pointerleave', (e) => { if (e.pointerType !== 'touch') { hover = -1; draw(); } });
    // the arrow keys go through the characters one by one
    canvas.addEventListener('keydown', (e) => {
        const by = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[e.key];
        if (!by) return;
        e.preventDefault();
        hover = hover < 0 ? Math.max(0, marked) : (hover + by + m.vocab) % m.vocab;
        draw();
    });
    canvas.addEventListener('blur', () => { hover = -1; draw(); });
    keepDrawn(canvas, draw);
    redrawEmb = draw;
}

function cosine(m, a, b) {
    const d = m.d;
    const e = m.t.tok_emb.data;
    let dot = 0;
    let na = 0;
    let nb = 0;
    for (let c = 0; c < d; c++) {
        const xa = e[a * d + c];
        const xb = e[b * d + c];
        dot += xa * xb;
        na += xa * xa;
        nb += xb * xb;
    }
    return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

// ---------- cosine explorer ----------
function buildCosExplorer() {
    const m = state.model;
    const selA = $('cos-a');
    const selB = $('cos-b');
    for (const sel of [selA, selB]) {
        for (let v = 0; v < m.vocab; v++) {
            const o = document.createElement('option');
            o.value = String(v);
            const ch = m.chars[v];
            o.textContent = ch === ' ' ? 'space' : ch === '\n' ? 'new line' : ch;
            sel.append(o);
        }
    }
    selA.value = String(m.stoi.e ?? 1);
    selB.value = String(m.stoi.o ?? 2);
    const draw = () => drawCos(parseInt(selA.value, 10), parseInt(selB.value, 10));
    selA.addEventListener('change', draw);
    selB.addEventListener('change', draw);
    keepDrawn($('cos-view'), draw);
    redrawCos = draw;
}

function drawCos(a, b) {
    const m = state.model;
    const c = fit($('cos-view'));
    if (!c) return;
    const { ctx, w, h } = c;

    const cos = cosine(m, a, b);
    const theta = Math.acos(Math.min(1, Math.max(-1, cos)));
    const e = m.t.tok_emb.data;
    const norm = (v) => {
        let s = 0;
        for (let i = 0; i < m.d; i++) s += e[v * m.d + i] ** 2;
        return Math.sqrt(s);
    };
    const na = norm(a);
    const nb = norm(b);
    // wide angles spread sideways, narrow ones reach up
    const scale = Math.min(h * 0.62, w * 0.4) / Math.max(na, nb);
    const cx = w * 0.5;
    const cy = h * (0.72 + 0.14 * Math.cos(theta / 2));

    const arrow = (angle, len, color, label) => {
        const x = cx + Math.cos(angle) * len * scale;
        const y = cy - Math.sin(angle) * len * scale;
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = mono(24);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(label, x + Math.cos(angle) * 18, y - Math.sin(angle) * 18);
    };
    const t = tokens();
    const base = (Math.PI - theta) / 2;
    arrow(base + theta, na, t.textBright, show(m.chars[a]));
    arrow(base, nb, t.mark, show(m.chars[b]));

    // the true angle between them
    ctx.strokeStyle = t.faint;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(cx, cy, 44, -(base + theta), -base);
    ctx.stroke();
    ctx.fillStyle = t.text;
    ctx.font = mono(18);
    ctx.fillText(`${(theta * 180 / Math.PI).toFixed(0)}°`, cx, cy - 60);

    let dot = 0;
    for (let i = 0; i < m.d; i++) dot += e[a * m.d + i] * e[b * m.d + i];
    $('cos-read').innerHTML = `cos <i>θ</i> = <b>${number(cos)}</b>, so <i>θ</i> = ${(theta * 180 / Math.PI).toFixed(1)}°<br>`
        + `<i>a</i> · <i>b</i> = ${na.toFixed(2)} × ${nb.toFixed(2)} × ${number(cos)} = <b>${number(dot)}</b>`;
}

// ---------- loop + wiring ----------
function loop(now) {
    if (state.playing && now - state.lastStep > 1000 / state.speed) {
        state.lastStep = now;
        stepToken();
    }
    requestAnimationFrame(loop);
}

$('step').addEventListener('click', () => {
    setPlaying(false);
    stepToken();
});
$('autoplay').addEventListener('click', () => {
    if (state.model) setPlaying(!state.playing);
});
$('reset').addEventListener('click', () => resetText());
$('copy-link').addEventListener('click', () => copyLink($('copy-link'), linkHash()));
$('preset').addEventListener('change', (e) => {
    if (e.target.value) $('prompt').value = e.target.value;
    resetText();
});
$('prompt').addEventListener('change', () => {
    syncPreset();
    resetText();
});
if (touch) $('prompt').addEventListener('keydown', (e) => { if (e.key === 'Enter') e.target.blur(); });
$('temp').addEventListener('input', (e) => {
    state.temperature = parseFloat(e.target.value);
    $('temp-out').textContent = state.temperature.toFixed(1);
    if (!state.playing) refresh(false);
});
$('topk').addEventListener('change', (e) => {
    state.topK = parseInt(e.target.value, 10);
    if (!state.playing) refresh(false);
});
$('topp').addEventListener('change', (e) => {
    state.topP = parseFloat(e.target.value);
    if (!state.playing) refresh(false);
});
$('greedy').addEventListener('change', (e) => setGreedy(e.target.checked));

// a typed prompt that matches no preset sets the picker to "Your own text"
function syncPreset() {
    const sel = $('preset');
    const typed = $('prompt').value;
    const known = [...sel.options].some((o) => o.value !== '' && o.value === typed);
    sel.value = known ? typed : '';
}

// Greedy always takes the largest score, which temperature, top-k and top-p
// cannot change, so they switch off while it is on.
function setGreedy(on) {
    state.greedy = on;
    $('greedy').checked = on;
    for (const name of ['temp', 'topk', 'topp']) {
        $(name).disabled = on;
        $(`${name}-field`).classList.toggle('is-off', on);
    }
    if (!state.playing) refresh(false);
}
$('speed').addEventListener('input', (e) => {
    state.speed = parseInt(e.target.value, 10);
    $('speed-out').textContent = `${state.speed} per second`;
});

bindKeys({
    g: () => $('autoplay').click(),
    s: () => $('step').click(),
    r: () => resetText(),
});

// a theme switch repaints every canvas in the new palette
onThemeChange(() => {
    if (!state.model) return;
    repaintHeatmaps();
    renderAttn();
    redrawEmb();
    redrawCos();
});
