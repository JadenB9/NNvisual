import { fetchWeights } from '../engine/weights.js';
import { fetchDataset } from '../engine/mnist.js';
import { ConvNet, conv2dForward } from '../engine/conv.js';
import { drawHeat, repaintHeatmaps } from '../ui/heat.js?v=10';
import { tokens, onThemeChange } from '../ui/theme.js?v=10';
import { parseLink, buildLink, putLinkInBar, copyLink } from '../ui/link.js?v=10';
import { bindKeys } from '../ui/keys.js?v=10';
import { Bars } from '../ui/bars.js?v=10';
import { initInputPanel } from '../ui/inputpanel.js?v=10';
import { touch, buildBrushPicker, makeClickable, prefersReducedMotion, showLoadError } from '../ui/controls.js?v=10';

const $ = (id) => document.getElementById(id);

const state = {
    net: null,
    input: new Float32Array(784),
    stages: null,
    scan: { kernel: 0, pos: 0, playing: false, speed: 6 },
    playKernel: [0, -1, 0, -1, 4, -1, 0, -1, 0],
    preRelu: false,
    normalize: false,
    inspect: null, // { stage, idx } of the feature map open in the inspector
};

const bars = new Bars($('bars'), [...Array(10).keys()].map(String));
const mapCanvases = { maps1: [], pool1: [], maps2: [], pool2: [] };

// grid size and headline for each clickable feature-map row
const EXAMPLE = 24;     // the 8 on the home page

const STAGE_INFO = {
    maps1: { name: 'Convolution 1', grid: 26, count: 8 },
    pool1: { name: 'Pooling 1', grid: 13, count: 8 },
    maps2: { name: 'Convolution 2', grid: 11, count: 16 },
    pool2: { name: 'Pooling 2', grid: 5, count: 16 },
};

let panel = null;

// what a shared link carries: the playground kernel, its normalize switch,
// the scan kernel and the pre-relu view
const LINK = {
    kernel: { nums: [-99, 99, 9] },
    norm: { oneOf: ['1'] },
    scan: { int: [0, 7] },
    prerelu: { oneOf: ['1'] },
};

function readLinkState() {
    const got = parseLink(location.hash, LINK);
    if (got.kernel && got.kernel.length === 9) state.playKernel = got.kernel;
    if (got.norm) {
        state.normalize = true;
        $('kernel-norm').checked = true;
    }
    if (got.scan != null) state.scan.kernel = got.scan;
    if (got.prerelu) {
        state.preRelu = true;
        $('pre-relu').checked = true;
    }
}

function linkHash() {
    const v = { kernel: state.playKernel.join(','), scan: String(state.scan.kernel) };
    if (state.normalize) v.norm = '1';
    if (state.preRelu) v.prerelu = '1';
    return buildLink(v);
}

function syncLink() {
    putLinkInBar(linkHash());
}

// ---------- boot ----------
(async function boot() {
    const fill = $('load-fill');
    const text = $('load-text');
    let test;
    try {
        const seen = [0, 0];
        const track = (i) => (got, total) => {
            seen[i] = total ? got / total : 0;
            const pct = Math.round(((seen[0] + seen[1]) / 2) * 100);
            fill.style.width = `${pct}%`;
            text.textContent = `Loading digits and weights, ${pct}%`;
        };
        const [w, testSet] = await Promise.all([
            fetchWeights('./data/weights/cnn-ref.bin', track(0)),
            fetchDataset('./data/mnist-test.bin', track(1)),
        ]);
        state.net = new ConvNet().loadTensors(w.tensors);
        state.acc = w.meta.testAcc;
        test = testSet;
    } catch (err) {
        showLoadError(text, err);
        throw err;
    }
    $('loader').classList.add('done');
    $('net-status').textContent = `It gets ${(state.acc * 100).toFixed(1)}% of the test digits right.`;

    buildStageCanvases();
    renderKernels();
    readLinkState();
    buildScanPicker();
    buildKernelEditor();

    panel = initInputPanel({
        drawId: 'draw', clearId: 'clear', undoId: 'undo',
        samplesId: 'samples', shuffleId: 'shuffle-samples', previewId: 'preview',
        testSet: test,
        onInput: (input) => {
            state.input = input;
            runForward();
        },
    });
    buildBrushPicker($('brush-pick'), (sigma) => panel.box.setBrush(sigma));

    panel.box.showExample(test.image(EXAMPLE));

    requestAnimationFrame(scanFrame);
})();

// ---------- stage rendering ----------
function makeRow(containerId, count, size) {
    const box = $(containerId);
    box.textContent = '';
    const list = [];
    for (let i = 0; i < count; i++) {
        const c = document.createElement('canvas');
        c.width = size;
        c.height = size;
        c.className = 'pix';
        box.append(c);
        list.push(c);
    }
    return list;
}

function buildStageCanvases() {
    mapCanvases.maps1 = makeRow('maps1', 8, 26);
    mapCanvases.pool1 = makeRow('pool1', 8, 13);
    mapCanvases.maps2 = makeRow('maps2', 16, 11);
    mapCanvases.pool2 = makeRow('pool2', 16, 5);
    wireReceptiveHover();
    wireMapClicks();
}

function renderKernels() {
    const box = $('kernels1');
    box.textContent = '';
    for (let k = 0; k < 8; k++) {
        const c = document.createElement('canvas');
        c.width = 3;
        c.height = 3;
        c.className = 'pix';
        c.title = `Kernel ${k + 1}`;
        drawHeat(c, state.net.c1w.subarray(k * 9, k * 9 + 9), 3, 3, { signed: true });
        box.append(c);
    }
}

// peak magnitude of the values currently shown for a conv row, so the whole row
// shares one scale and maps stay comparable to each other
function rowPeak(data) {
    let peak = 1e-9;
    for (const v of data) peak = Math.max(peak, Math.abs(v));
    return peak;
}

// the tensor a given row is showing right now, from before relu if asked
function stageData(stage) {
    const s = state.stages;
    if (stage === 'maps1') return state.preRelu ? s.conv1 : s.relu1;
    if (stage === 'maps2') return state.preRelu ? s.conv2 : s.relu2;
    if (stage === 'pool1') return s.pool1.out;
    return s.pool2.out;
}

// one scale per row, so maps in a row stay comparable; the pools always keep the
// post-relu scale so the toggle never changes how they look
function rowScale(stage) {
    if (stage === 'pool1') return rowPeak(state.stages.relu1);
    if (stage === 'pool2') return rowPeak(state.stages.relu2);
    return rowPeak(stageData(stage));
}

function drawMaps() {
    const s = state.stages;
    if (!s) return;
    const signed = state.preRelu;

    const conv1Data = stageData('maps1');
    const peak1 = rowScale('maps1');
    const poolPeak1 = rowScale('pool1');
    for (let k = 0; k < 8; k++) {
        drawHeat(mapCanvases.maps1[k], conv1Data.subarray(k * 676, (k + 1) * 676), 26, 26, { signed, max: peak1 });
        drawHeat(mapCanvases.pool1[k], s.pool1.out.subarray(k * 169, (k + 1) * 169), 13, 13, { max: poolPeak1 });
    }

    const conv2Data = stageData('maps2');
    const peak2 = rowScale('maps2');
    const poolPeak2 = rowScale('pool2');
    for (let k = 0; k < 16; k++) {
        drawHeat(mapCanvases.maps2[k], conv2Data.subarray(k * 121, (k + 1) * 121), 11, 11, { signed, max: peak2 });
        drawHeat(mapCanvases.pool2[k], s.pool2.out.subarray(k * 25, (k + 1) * 25), 5, 5, { max: poolPeak2 });
    }
    drawHeat($('flat'), s.flat, 400, 1, { max: poolPeak2 });

    const when = state.preRelu ? 'before' : 'after';
    $('cap1').textContent = `One 26 × 26 map per kernel, ${when} ReLU.`;
    $('cap2').textContent = `16 kernels, each over all 8 maps, ${when} ReLU.`;
}

function runForward() {
    if (!state.net) return;
    const s = state.net.forward(state.input);
    state.stages = s;

    drawMaps();

    // a blank pad still gives ten numbers, but there is no answer to point out
    const blank = !state.input.some((v) => v > 0.02);
    let best = 0;
    for (let o = 1; o < 10; o++) if (s.probs[o] > s.probs[best]) best = o;
    bars.update(Array.from(s.probs), blank ? -1 : best);
    $('pred').textContent = blank ? '–' : String(best);

    state.scan.pos = 0; // restart the scan against fresh input
    drawScan();
    drawInspector();
    runPlayground();
}

// ---------- receptive field hover ----------
const FIELD = {
    maps1: { grid: 26, rect: (x, y) => [x, y, 3, 3] },
    pool1: { grid: 13, rect: (x, y) => [x * 2, y * 2, 4, 4] },
    maps2: { grid: 11, rect: (x, y) => [x * 2, y * 2, 8, 8] },
    pool2: { grid: 5, rect: (x, y) => [x * 4, y * 4, 10, 10] },
};

function fieldAt(stage, c, e) {
    const { grid, rect } = FIELD[stage];
    const r = c.getBoundingClientRect();
    const x = Math.min(grid - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * grid)));
    const y = Math.min(grid - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * grid)));
    return rect(x, y);
}

function wireReceptiveHover() {
    if (touch) {
        // a finger covers a map this small, and the digit is a screen away: it slides
        // over the enlarged map instead, with the digit next to it
        const map = $('insp-map');
        const show = (e) => { if (state.inspect) drawField($('insp-field'), fieldAt(state.inspect.stage, map, e)); };
        map.addEventListener('pointerdown', show);
        map.addEventListener('pointermove', show);
        return;
    }
    for (const stage of Object.keys(FIELD)) {
        for (const c of mapCanvases[stage]) {
            c.addEventListener('pointermove', (e) => drawField($('preview'), fieldAt(stage, c, e)));
            c.addEventListener('pointerleave', () => drawField($('preview'), null));
        }
    }
}

function drawField(canvas, rect) {
    drawHeat(canvas, state.input, 28, 28, { max: 1 });
    if (!rect) return;
    const ctx = canvas.getContext('2d');
    const px = canvas.width / 28;
    const [x, y, w, h] = rect;
    ctx.strokeStyle = tokens().mark;
    ctx.lineWidth = 2;
    ctx.strokeRect(x * px + 1, y * px + 1, Math.min(w, 28 - x) * px - 2, Math.min(h, 28 - y) * px - 2);
}

// ---------- feature-map inspector ----------
function wireMapClicks() {
    for (const stage of Object.keys(STAGE_INFO)) {
        mapCanvases[stage].forEach((c, idx) => {
            makeClickable(c, `Enlarge ${STAGE_INFO[stage].name}, map ${idx + 1}`, () => {
                state.inspect = { stage, idx };
                drawInspector();
                // on a phone the inspector opens far below the map that was tapped
                $('inspector').scrollIntoView({ block: 'nearest', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
            });
        });
    }
}

function drawInspector() {
    const pick = state.inspect;
    for (const stage of Object.keys(STAGE_INFO)) {
        mapCanvases[stage].forEach((c, idx) => c.classList.toggle('is-open', pick?.stage === stage && pick.idx === idx));
    }
    $('insp-hint').hidden = Boolean(pick);
    if (!pick || !state.stages) {
        $('inspector').hidden = true;
        return;
    }
    const info = STAGE_INFO[pick.stage];
    const grid = info.grid;
    const len = grid * grid;
    const data = stageData(pick.stage).subarray(pick.idx * len, (pick.idx + 1) * len);
    const isConv = pick.stage === 'maps1' || pick.stage === 'maps2';

    const canvas = $('insp-map');
    canvas.width = grid;
    canvas.height = grid;
    drawHeat(canvas, data, grid, grid, { signed: state.preRelu && isConv, max: rowScale(pick.stage) });

    if (touch) drawField($('insp-field'), null);
    $('insp-cap').textContent = `${info.name}, map ${pick.idx + 1} of ${info.count}`;

    const wrap = $('insp-kernel-wrap');
    wrap.hidden = pick.stage !== 'maps1';
    if (pick.stage === 'maps1') {
        drawHeat($('insp-kernel'), state.net.c1w.subarray(pick.idx * 9, pick.idx * 9 + 9), 3, 3, { signed: true });
    }

    let lo = Infinity;
    let hi = -Infinity;
    for (const v of data) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    let why;
    if (pick.stage === 'maps1') {
        why = 'The kernel’s response at all 26 × 26 positions of your drawing.';
    } else if (pick.stage === 'maps2') {
        why = 'Each map of this layer mixes all 8 pooled maps at once, so there is no single kernel to show.';
    } else {
        why = 'Pooling kept the largest value of each 2 × 2 block in the map above it.';
    }
    $('insp-note').textContent = `${why} Values run from ${number(lo)} to ${number(hi)}, on the same scale as the rest of its row.`;

    $('inspector').hidden = false;
}

$('insp-close').addEventListener('click', () => {
    const { stage, idx } = state.inspect;
    state.inspect = null;
    drawInspector();
    mapCanvases[stage][idx].focus({ preventScroll: true });
});

$('pre-relu').addEventListener('change', (e) => {
    state.preRelu = e.target.checked;
    drawMaps();
    drawInspector();
    syncLink();
});

// ---------- scan mode ----------
function buildScanPicker() {
    const box = $('scan-kernel-pick');
    box.textContent = '';
    for (let k = 0; k < 8; k++) {
        const c = document.createElement('canvas');
        c.width = 3;
        c.height = 3;
        c.className = 'pix' + (k === state.scan.kernel ? ' is-active' : '');
        c.setAttribute('aria-pressed', String(k === state.scan.kernel));
        drawHeat(c, state.net.c1w.subarray(k * 9, k * 9 + 9), 3, 3, { signed: true });
        makeClickable(c, `Scan with kernel ${k + 1}`, () => {
            state.scan.kernel = k;
            state.scan.pos = 0;
            box.querySelectorAll('canvas').forEach((x) => {
                x.classList.toggle('is-active', x === c);
                x.setAttribute('aria-pressed', String(x === c));
            });
            drawScan();
            syncLink();
        });
        box.append(c);
    }
}

function scanFrame() {
    if (state.scan.playing) {
        state.scan.pos += state.scan.speed;
        if (state.scan.pos >= 675) {
            state.scan.pos = 675;
            setScanning(false);
        }
        drawScan();
    }
    requestAnimationFrame(scanFrame);
}

function drawScan() {
    if (!state.stages) return;
    const k = state.scan.kernel;
    const pos = Math.min(675, Math.floor(state.scan.pos));
    const oy = Math.floor(pos / 26);
    const ox = pos % 26;

    $('scan-pos').value = String(pos);
    $('scan-pos-v').textContent = `${pos + 1} of 676`;

    // input with the sliding window
    const inC = $('scan-input');
    drawHeat(inC, state.input, 28, 28, { max: 1 });
    const ctx = inC.getContext('2d');
    const px = inC.width / 28;
    ctx.strokeStyle = tokens().mark;
    ctx.lineWidth = 2;
    ctx.strokeRect(ox * px + 0.5, oy * px + 0.5, 3 * px - 1, 3 * px - 1);

    // feature map painted up to pos (values are the real conv outputs)
    const mapC = $('scan-map');
    const conv = state.stages.conv1.subarray(k * 676, (k + 1) * 676);
    const revealed = new Float32Array(676);
    let peak = 1e-9;
    for (const v of conv) peak = Math.max(peak, Math.abs(v));
    for (let i = 0; i <= pos; i++) revealed[i] = conv[i];
    drawHeat(mapC, revealed, 26, 26, { signed: true, max: peak });

    // the arithmetic at this position, laid out the way the window lies
    const kw = state.net.c1w.subarray(k * 9, k * 9 + 9);
    let sum = state.net.c1b[k];
    const rows = [];
    for (let ky = 0; ky < 3; ky++) {
        const tr = document.createElement('tr');
        for (let kx = 0; kx < 3; kx++) {
            const pv = state.input[(oy + ky) * 28 + ox + kx];
            const wv = kw[ky * 3 + kx];
            sum += pv * wv;
            const td = document.createElement('td');
            const product = document.createElement('b');
            product.textContent = number(pv * wv);
            product.className = pv * wv >= 0.005 ? 'pos' : pv * wv <= -0.005 ? 'neg' : '';
            td.append(`${number(pv)} × ${number(wv)}`, product);
            tr.append(td);
        }
        rows.push(tr);
    }
    $('arith').replaceChildren(...rows);
    $('arith-cap').textContent = `Pixel × weight at row ${oy + 1}, column ${ox + 1}`;
    const bold = (v) => {
        const b = document.createElement('b');
        b.textContent = number(v, 3);
        return b;
    };
    $('arith-sum').replaceChildren(`Added up, with a bias of ${number(state.net.c1b[k])}: `, bold(sum), '. After ReLU: ', bold(Math.max(0, sum)), '.');
}

const number = (v, places = 2) => {
    const text = v.toFixed(places);
    return Number(text) === 0 ? text.replace('-', '') : text.replace('-', '−');
};

function setScanning(on) {
    state.scan.playing = on;
    $('scan-play').textContent = on ? 'Pause' : 'Scan';
}

$('scan-play').addEventListener('click', () => {
    setScanning(!state.scan.playing);
    if (state.scan.playing && state.scan.pos >= 675) state.scan.pos = 0;
});
$('scan-step').addEventListener('click', () => {
    setScanning(false);
    state.scan.pos = Math.min(675, Math.floor(state.scan.pos) + 1);
    drawScan();
});
$('scan-reset').addEventListener('click', () => {
    setScanning(false);
    state.scan.pos = 0;
    drawScan();
});
$('scan-speed').addEventListener('input', (e) => {
    state.scan.speed = parseInt(e.target.value, 10);
});
$('scan-pos').addEventListener('input', (e) => {
    setScanning(false);
    state.scan.pos = parseInt(e.target.value, 10);
    drawScan();
});

// ---------- kernel playground ----------
const PRESETS = {
    'All edges': [0, -1, 0, -1, 4, -1, 0, -1, 0],
    'Vertical edges': [-1, 0, 1, -2, 0, 2, -1, 0, 1],
    'Horizontal edges': [-1, -2, -1, 0, 0, 0, 1, 2, 1],
    Sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
    Blur: [0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11],
    Emboss: [-2, -1, 0, -1, 1, 1, 0, 1, 2],
    'No change': [0, 0, 0, 0, 1, 0, 0, 0, 0],
};

function buildKernelEditor() {
    const box = $('kernel-edit');
    box.textContent = '';
    for (let i = 0; i < 9; i++) {
        const inp = document.createElement('input');
        if (touch) {
            // the decimal pad of an iPhone has no minus sign, the keyboard for a number field does
            inp.type = 'number';
            inp.step = 'any';
            inp.enterKeyHint = 'done';
            inp.addEventListener('focus', () => inp.select());
            inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') inp.blur(); });
        } else {
            inp.type = 'text';
            inp.inputMode = 'decimal';
        }
        inp.setAttribute('aria-label', `Weight in row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}`);
        inp.value = String(state.playKernel[i]);
        inp.addEventListener('change', () => {
            const v = parseFloat(inp.value);
            // a shared link carries weights up to this size
            state.playKernel[i] = Number.isFinite(v) ? Math.max(-99, Math.min(99, v)) : 0;
            inp.value = String(state.playKernel[i]);
            runPlayground();
            syncLink();
        });
        box.append(inp);
    }
    const presets = $('kernel-presets');
    presets.textContent = '';
    for (const name of Object.keys(PRESETS)) {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'mini-btn';
        b.textContent = name;
        b.addEventListener('click', () => {
            state.playKernel = PRESETS[name].slice();
            [...box.children].forEach((inp, i) => { inp.value = String(state.playKernel[i]); });
            runPlayground();
            syncLink();
        });
        presets.append(b);
    }
}

// dividing by the sum of |entries| keeps the response in the same range as the
// input instead of letting big weights blow the scale out
function effectiveKernel() {
    const k = Float32Array.from(state.playKernel);
    if (!state.normalize) return k;
    let mass = 0;
    for (const v of k) mass += Math.abs(v);
    if (mass === 0) return k;
    for (let i = 0; i < k.length; i++) k[i] /= mass;
    return k;
}

// the picture is auto-scaled to its own peak, so normalizing never changes what
// it looks like, only the size of the numbers. Show that number.
function updateNormNote(peak) {
    let mass = 0;
    for (const v of state.playKernel) mass += Math.abs(v);
    let how = 'The weights are used as typed.';
    if (state.normalize && mass === 0) how = 'All weights are zero, so there is nothing to divide by.';
    else if (state.normalize) {
        how = `Each weight is divided by ${mass.toFixed(2)}, the sum of their sizes, which keeps the response in the range `
            + 'of the input. The picture looks the same because it is always scaled to its own peak.';
    }
    $('norm-note').textContent = `${how} The strongest response is ${peak.toFixed(3)}.`;
}

$('kernel-norm').addEventListener('change', (e) => {
    state.normalize = e.target.checked;
    runPlayground();
    syncLink();
});
$('copy-link').addEventListener('click', () => copyLink($('copy-link'), linkHash()));

bindKeys({
    s: () => $('scan-play').click(),
    n: () => $('scan-step').click(),
    r: () => $('scan-reset').click(),
    c: () => panel && panel.box.clear(),
});

function runPlayground() {
    const out = conv2dForward(state.input, effectiveKernel(), null, 1, 28, 28, 1, 3, 3);
    drawHeat($('play-out'), out, 26, 26, { signed: true });
    let peak = 0;
    for (const v of out) peak = Math.max(peak, Math.abs(v));
    updateNormNote(peak);
}

// a theme switch repaints every canvas in the new palette; the strips and
// maps come back through the heatmap registry, the scan adds its window
onThemeChange(() => {
    if (!state.stages) return;
    repaintHeatmaps();
    panel.box.render();
    drawScan();
});
