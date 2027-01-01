import { mulberry32, shuffle } from '../engine/rng.js';
import { fillDigits } from '../ui/inputpanel.js?v=9';
import { fit, axes, keepDrawn, pixelAxes, mono } from '../ui/plot.js?v=9';
import { MLP } from '../engine/mlp.js';
import { fetchWeights } from '../engine/weights.js';
import { fetchDataset } from '../engine/mnist.js';
import { DrawBox } from '../ui/drawbox.js?v=9';
import { drawHeat, repaintHeatmaps } from '../ui/heat.js?v=9';
import { tokens, onThemeChange } from '../ui/theme.js?v=9';
import { parseLink, buildLink, putLinkInBar, copyLink } from '../ui/link.js?v=9';
import { bindKeys } from '../ui/keys.js?v=9';
import { Bars } from '../ui/bars.js?v=9';
import { LineChart } from '../ui/charts.js?v=9';
import { Pipeline } from './mlp-pipeline.js?v=9';
import { CLICK, aDigit, buildBrushPicker, segButton, makeClickable, prefersReducedMotion, showLoadError } from '../ui/controls.js?v=9';

const $ = (id) => document.getElementById(id);

const state = {
    train: null,          // mnist train dataset
    test: null,           // mnist test dataset
    ref: null,            // pretrained weights file
    net: null,
    hiddenSizes: [32, 16],
    usingRef: true,
    netSeed: 1,
    lr: 0.1,
    batch: 32,
    source: 'mnist',
    playing: false,
    stopAtEpochEnd: false,
    epoch: 0,
    cursor: 0,
    order: [],
    input: new Float32Array(784),
    userData: [],          // {label, px: number[784] 0..255}
    pickedLabel: null,
    probe: null,           // gradient-descent probe {alphas, losses, lr}
    lastBatch: null,       // {x, y, n} for the probe
};

const STORE_KEY = 'nnvisual-userdata-v1';

// what a shared link carries: the architecture and the two training dials
const LINK = {
    layers: { ints: [2, 48, 3] },
    lr: { oneOf: ['0.01', '0.05', '0.1', '0.3', '1'] },
    batch: { oneOf: ['16', '32', '64'] },
};
const LAYER_MIN = 2;
const LAYER_MAX = 48;
const MAX_EXAMPLES = 500;
const PIN_NOTE = 'Pin a run once it has trained, then change the learning rate or the layers and train again to compare the two.';
let pinned = null;   // description of the run pinned on the charts

// ---------- dom ----------
const pipeline = new Pipeline($('pipeline'), $('inspector'), $('insp-heat'), $('insp-text'));
const bars = new Bars($('bars'), [...Array(10).keys()].map(String));
const lossChart = new LineChart($('chart-loss'), [{ color: 'mark', label: 'This run' }], { emptyMax: 2.4, format: (v) => v.toFixed(3) });
const accChart = new LineChart($('chart-acc'), [{ color: 'mark', label: 'This run' }], { yMax: 1, format: (v) => `${(v * 100).toFixed(1)}%` });

const EXAMPLE = 35;     // the 4 on the home page
const draw = new DrawBox($('draw'), { onchange: onDrawChange });
const dataDraw = new DrawBox($('data-draw'), { onchange: updateAddButton });
pixelAxes($('draw'), 28, 7);
pixelAxes($('data-draw'), 28, 7);
keepDrawn($('bowl'), drawBowl);
$('pin-note').textContent = PIN_NOTE;

function updateAddButton() {
    $('add-example').disabled = dataDraw.empty || state.pickedLabel == null;
}

// ---------- boot ----------
(async function boot() {
    const fill = $('load-fill');
    const text = $('load-text');
    try {
        const seen = [0, 0];
        const track = (i) => (got, total) => {
            seen[i] = total ? got / total : 0;
            const pct = Math.round(((seen[0] + seen[1]) / 2) * 100);
            fill.style.width = `${pct}%`;
            text.textContent = `Loading digits and weights, ${pct}%`;
        };
        const [test, ref] = await Promise.all([
            fetchDataset('./data/mnist-test.bin', track(0)),
            fetchWeights('./data/weights/mlp-ref.bin', track(1)),
        ]);
        state.test = test;
        state.ref = ref;
    } catch (err) {
        showLoadError(text, err);
        throw err;
    }
    $('loader').classList.add('done');

    loadUserData();
    buildRefNet();
    readLinkState();
    buildBrushPicker($('brush-pick'), (sigma) => {
        draw.setBrush(sigma);
        dataDraw.setBrush(sigma);
    });
    renderLayerEditor();
    renderLabelPick();
    renderGallery();
    fillSamples();
    draw.showExample(state.test.image(EXAMPLE));
    updateStatus();
    requestAnimationFrame(frame);
    loadTraining().catch(() => { /* pressing Train tries again and says so */ });
})();

// The digits to train on are most of the download, and drawing one doesn't need
// them: they come in after the page works.
let training = null;
function loadTraining() {
    training ||= fetchDataset('./data/mnist-train.bin').then(
        (set) => { state.train = set; },
        (err) => { training = null; throw err; },
    );
    return training;
}

function buildRefNet() {
    const sizes = state.ref.meta.sizes;
    state.hiddenSizes = sizes.slice(1, -1);
    state.net = new MLP(sizes, { hidden: state.ref.meta.hidden }, mulberry32(state.netSeed));
    state.net.loadTensors(state.ref.tensors);
    state.usingRef = true;
    resetTrainingState();
}

function freshNet() {
    state.net = new MLP([784, ...state.hiddenSizes, 10], { hidden: 'relu' }, mulberry32(++state.netSeed));
    state.usingRef = false;
    resetTrainingState();
}

// ---------- shareable settings ----------
// Fresh nets and the epoch shuffle are seeded, so two people opening the same
// link and pressing "1 epoch" see the same loss curve.
function readLinkState() {
    const got = parseLink(location.hash, LINK);
    if (got.lr) {
        $('lr').value = got.lr;
        state.lr = parseFloat(got.lr);
    }
    if (got.batch) {
        $('batch').value = got.batch;
        state.batch = parseInt(got.batch, 10);
    }
    if (got.layers && JSON.stringify(got.layers) !== JSON.stringify(state.hiddenSizes)) {
        state.hiddenSizes = got.layers;
        freshNet();
    }
}

function linkHash() {
    return buildLink({ layers: state.hiddenSizes.join(','), lr: $('lr').value, batch: $('batch').value });
}

function syncLink() {
    putLinkInBar(linkHash());
}

function resetTrainingState() {
    state.epoch = 0;
    state.cursor = 0;
    state.order = [];
    state.playing = false;
    state.stopAtEpochEnd = false;
    state.probe = null;
    state.lastBatch = null;
    lastLoss = null;
    epochLosses = [];
    $('train').textContent = 'Train';
    $('train-note').textContent = '';
    lossChart.reset();
    accChart.reset();
    $('pin-run').disabled = true;
    $('shape-note').textContent = state.net.sizes.join('-');
    renderWeightGallery();
    centerStep();
    classify();
    updateStats();
    updateStatus();
}

// ---------- input / classify ----------
function onDrawChange() {
    state.input = draw.input;
    drawHeat($('preview'), state.input, 28, 28, { max: 1 });
    $('export-png').disabled = !state.input.some((v) => v > 0.02);
    classify(true);
}

function classify(pulse = false) {
    if (!state.net) return;
    const fwd = state.net.forwardBatch(state.input, 1);
    state.lastFwd = fwd;
    const nOut = 10;
    const logits = fwd.acts[fwd.acts.length - 1];
    const showLogits = $('show-logits').checked;
    let best = 0;
    for (let o = 1; o < nOut; o++) if (fwd.out[o] > fwd.out[best]) best = o;

    // a blank pad still gives ten numbers, but there is no answer to point out
    const top = draw.empty ? -1 : best;
    if (showLogits) {
        // map logits into [0,1] for the bar widths, print the true values
        let lo = Infinity;
        let hi = -Infinity;
        for (let o = 0; o < nOut; o++) { lo = Math.min(lo, logits[o]); hi = Math.max(hi, logits[o]); }
        const span = hi - lo || 1;
        const vals = [...Array(nOut).keys()].map((o) => (logits[o] - lo) / span);
        bars.update(vals, top);
        for (let o = 0; o < nOut; o++) bars.rows[o].value.textContent = logits[o].toFixed(2).replace('-', '−');
    } else {
        bars.update(Array.from(fwd.out.slice(0, 10)), top);
    }
    $('pred').textContent = draw.empty ? '–' : String(best);

    pipeline.setState(state.net, { acts: fwd.acts, zs: fwd.zs, out: fwd.out }, state.input);
    if (pulse && !prefersReducedMotion()) pipeline.startPulse();
    pipeline.draw();
}

// ---------- samples strip ----------
function fillSamples() {
    fillDigits($('samples'), state.test, {
        label: (d) => `Load a test digit: ${d}`,
        onPick: (img) => draw.setValue(img),
    });
}

// ---------- training data assembly ----------
function trainingSet() {
    if (state.source === 'mnist') return { kind: 'mnist', count: state.train ? state.train.count : 0 };
    const user = state.userData;
    if (state.source === 'user') return { kind: 'user', count: user.length };
    return { kind: 'both', count: state.train ? state.train.count + user.length : 0 };
}

function fillTrainBatch(x, y, batchSize) {
    const set = trainingSet();
    if (set.count === 0) return 0;
    if (state.order.length !== set.count) {
        state.order = shuffle([...Array(set.count).keys()], mulberry32(state.epoch + 99));
        state.cursor = 0;
    }
    const n = Math.min(batchSize, set.count - state.cursor);
    for (let b = 0; b < n; b++) {
        const gi = state.order[state.cursor + b];
        if (set.kind === 'user' || (set.kind === 'both' && gi >= state.train.count)) {
            const ex = state.userData[set.kind === 'user' ? gi : gi - state.train.count];
            for (let p = 0; p < 784; p++) x[b * 784 + p] = ex.px[p] / 255;
            y[b] = ex.label;
        } else {
            const off = gi * 784;
            for (let p = 0; p < 784; p++) x[b * 784 + p] = state.train.pixels[off + p] / 255;
            y[b] = state.train.labels[gi];
        }
    }
    state.cursor += n;
    return n;
}

// ---------- the training loop ----------
const batchX = new Float32Array(64 * 784);
const batchY = new Uint8Array(64);
let lastLoss = null;
let epochLosses = [];

function frame() {
    const budgetMs = 11;
    if (state.playing) {
        const start = performance.now();
        while (performance.now() - start < budgetMs) {
            const n = fillTrainBatch(batchX, batchY, state.batch);
            if (n === 0) { setPlaying(false); break; }
            lastLoss = state.net.trainBatch(batchX, batchY, n, state.lr);
            epochLosses.push(lastLoss);
            state.lastBatch = { x: batchX.slice(0, n * 784), y: batchY.slice(0, n), n };
            if (state.cursor >= trainingSet().count) {
                endOfEpoch();
                if (state.stopAtEpochEnd) setPlaying(false);
                break;
            }
        }
        classify();
        updateStats();
    }
    if (pipeline.tick()) pipeline.draw();
    requestAnimationFrame(frame);
}

function endOfEpoch() {
    state.epoch++;
    state.cursor = 0;
    state.order = [];
    const meanLoss = epochLosses.reduce((a, b) => a + b, 0) / Math.max(1, epochLosses.length);
    epochLosses = [];
    const acc = testAccuracy();
    lossChart.push(meanLoss);
    accChart.push(acc);
    $('pin-run').disabled = false;
    if (state.epoch % 2 === 0) renderWeightGallery();
    probeLoss();
    updateStatus();
}

// one minibatch of SGD, then the backward pass that produced it, replayed
function stepBatch() {
    if (noDigits(stepBatch)) return;
    setPlaying(false);
    const n = fillTrainBatch(batchX, batchY, state.batch);
    if (n === 0) return;
    lastLoss = state.net.trainBatch(batchX, batchY, n, state.lr);
    epochLosses.push(lastLoss);
    state.lastBatch = { x: batchX.slice(0, n * 784), y: batchY.slice(0, n), n };
    state.usingRef = false;
    if (state.cursor >= trainingSet().count) endOfEpoch();
    else probeLoss();
    classify();
    updateStats();
    updateStatus();
    if (!prefersReducedMotion()) pipeline.startBackprop();
    $('train-note').textContent = `One batch of ${n}, loss ${lastLoss.toFixed(3)}. Its gradients are sweeping back through the diagram.`;
}

// training on your own digits needs at least one of them, and MNIST has to be here;
// then does what was pressed once it is
let waiting = null;
function noDigits(then) {
    if (!state.train && state.source !== 'user') {
        const first = !waiting;
        waiting = then;
        $('train-note').textContent = 'The training digits are still loading. This starts once they are here.';
        if (first) {
            loadTraining().then(() => {
                const go = waiting;
                waiting = null;
                $('train-note').textContent = '';
                go();
            }, (err) => {
                waiting = null;
                $('train-note').textContent = `The training digits could not be loaded (${err.message}). Press the button to try again.`;
            });
        }
        return true;
    }
    if (trainingSet().count > 0) return false;
    $('train-note').textContent = 'You have no digits yet. Draw some under “Teach it your handwriting” first.';
    return true;
}

// keep this run's curves on the charts so the next run can be compared to it
function togglePin() {
    if (pinned) {
        lossChart.unpin();
        accChart.unpin();
        pinned = null;
    } else {
        if (!lossChart.pin('Pinned')) return;
        accChart.pin('Pinned');
        const layers = state.net.sizes.slice(1, -1).join(' and ');
        pinned = `${layers} hidden neurons, learning rate ${state.lr}, batches of ${state.batch}, ${state.epoch} ${state.epoch === 1 ? 'epoch' : 'epochs'}`;
    }
    $('pin-run').textContent = pinned ? 'Unpin' : 'Pin this run';
    $('pin-run').disabled = !pinned && state.epoch === 0;
    $('pin-note').textContent = pinned ? `The dashed line is the pinned run: ${pinned}.` : PIN_NOTE;
}

function testAccuracy() {
    // always measured on the held-out MNIST test set
    const n = 500; // half the test set per epoch keeps it snappy
    const x = new Float32Array(n * 784);
    const y = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
        const off = i * 784;
        for (let p = 0; p < 784; p++) x[i * 784 + p] = state.test.pixels[off + p] / 255;
        y[i] = state.test.labels[i];
    }
    return state.net.accuracy(x, y, n);
}

function userAccuracy() {
    if (!state.userData.length) return null;
    const n = state.userData.length;
    const x = new Float32Array(n * 784);
    const y = new Uint8Array(n);
    state.userData.forEach((ex, i) => {
        for (let p = 0; p < 784; p++) x[i * 784 + p] = ex.px[p] / 255;
        y[i] = ex.label;
    });
    return state.net.accuracy(x, y, n);
}

function setPlaying(on, oneEpoch = false) {
    if (on && noDigits(() => setPlaying(on, oneEpoch))) return;
    state.stopAtEpochEnd = on && oneEpoch;
    // the pretrained net was trained with Adam on a decaying schedule; plain
    // SGD at a big step can knock it out of its valley, which looks like a bug
    if (on && state.usingRef && state.lr >= 0.1) {
        $('train-note').textContent = 'You are continuing from the trained network. It was trained with a gentler '
            + 'optimizer, so steps this big may lower its accuracy at first. Try 0.01, or press Reset for a new one.';
    } else if (on) {
        $('train-note').textContent = '';
    }
    state.playing = on;
    $('train').textContent = on ? 'Pause' : 'Train';
    if (on && state.usingRef) {
        state.usingRef = false;
        updateStatus();
    }
}

// ---------- gradient descent probe (the "bowl") ----------
function probeLoss() {
    if (!state.lastBatch || !state.net.lastGrads) return;
    const { gw, gb } = state.net.lastGrads;
    const net = state.net;
    // measured on the last batch, because that's the surface the step was
    // taken on
    const { x, y, n } = state.lastBatch;

    // save weights
    const savedW = net.weights.map((w) => w.slice());
    const savedB = net.biases.map((b) => b.slice());

    const span = state.lr * 2.5;
    const alphas = [];
    const losses = [];
    for (let k = 0; k <= 24; k++) {
        const alpha = -span * 0.15 + (k / 24) * span * 1.15;
        for (let l = 0; l < net.depth; l++) {
            const w = net.weights[l];
            const sw = savedW[l];
            const g = gw[l];
            for (let i = 0; i < w.length; i++) w[i] = sw[i] - alpha * g[i];
            const b = net.biases[l];
            const sb = savedB[l];
            const gbl = gb[l];
            for (let i = 0; i < b.length; i++) b[i] = sb[i] - alpha * gbl[i];
        }
        alphas.push(alpha);
        losses.push(net.evalLoss(x, y, n));
    }
    // restore
    for (let l = 0; l < net.depth; l++) {
        net.weights[l].set(savedW[l]);
        net.biases[l].set(savedB[l]);
    }
    state.probe = { alphas, losses, lr: state.lr };
    drawBowl();
}

// The slider runs from 0 to 2.5 times the learning rate the curve was measured
// for, so 40 is that learning rate itself.
function sliderStep() {
    return ($('bowl-lr').value / 100) * 2.5 * (state.probe ? state.probe.lr : state.lr);
}

function centerStep() {
    $('bowl-lr').value = '40';
    drawBowl();
}

function drawBowl() {
    const c = fit($('bowl'));
    $('bowl-lr-out').textContent = sliderStep().toFixed(3);
    if (!c) return;
    const { ctx } = c;
    const t = tokens();
    if (!state.probe) {
        const p = axes(c, { x: { min: 0, max: 1, ticks: [], label: 'step size' }, y: { min: 0, max: 1, ticks: [] } });
        ctx.fillStyle = t.muted;
        ctx.font = mono(12);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('Train one batch to measure this', (p.left + p.right) / 2, (p.top + p.bottom) / 2);
        return;
    }
    const { alphas, losses } = state.probe;
    const lo = Math.min(...losses);
    const hi = Math.max(...losses);
    const room = (hi - lo || Math.abs(hi) || 1) * 0.18;
    const { xAt, yAt, left, right } = axes(c, {
        x: { min: alphas[0], max: alphas[alphas.length - 1], label: 'step size' },
        y: { min: lo - room * 0.4, max: hi + room, format: (v) => String(Number(v.toPrecision(3))) },
    });

    ctx.strokeStyle = t.mark;
    ctx.lineWidth = 2;
    ctx.beginPath();
    alphas.forEach((a, i) => ctx.lineTo(xAt(a), yAt(losses[i])));
    ctx.stroke();

    const lossAt = (alpha) => {
        for (let i = 1; i < alphas.length; i++) {
            if (alpha <= alphas[i]) {
                const f = (alpha - alphas[i - 1]) / (alphas[i] - alphas[i - 1]);
                return losses[i - 1] + f * (losses[i] - losses[i - 1]);
            }
        }
        return losses[losses.length - 1];
    };
    // where the weights are now, and where the chosen step would land
    const mark = (alpha, color, label) => {
        const x = xAt(alpha);
        const y = yAt(lossAt(alpha));
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = mono(12, 700);
        ctx.textBaseline = 'alphabetic';
        const half = ctx.measureText(label).width / 2;
        ctx.textAlign = 'center';
        const lx = Math.max(left + half + 6, Math.min(right - half - 6, x));
        ctx.lineWidth = 5;
        ctx.lineJoin = 'round';
        ctx.strokeStyle = t.page;       // keeps the curve out of the letters
        ctx.strokeText(label, lx, y - 11);
        ctx.fillText(label, lx, y - 11);
    };
    const step = sliderStep();
    // the two labels would sit on top of each other for a tiny step
    const close = xAt(step) - xAt(0) < 90;
    mark(0, t.ink, close ? '' : 'now');
    mark(step, t.err, `step ${step.toFixed(3)}`);
}

// ---------- weight gallery ----------
function renderWeightGallery() {
    const box = $('weight-gallery');
    box.textContent = '';
    const n1 = state.net.sizes[1];
    const w = state.net.weights[0];
    for (let j = 0; j < n1; j++) {
        const c = document.createElement('canvas');
        c.width = 28;
        c.height = 28;
        c.className = 'pix';
        c.title = `Hidden layer 1, neuron ${j + 1}`;
        drawHeat(c, w.subarray(j * 784, (j + 1) * 784), 28, 28, { signed: true });
        box.append(c);
    }
}

// ---------- layer editor ----------
function renderLayerEditor() {
    const box = $('layers');
    box.textContent = '';
    state.hiddenSizes.forEach((_, idx) => {
        const chip = document.createElement('div');
        chip.className = 'layer-chip';
        const label = document.createElement('span');
        label.className = 'lc-label';
        label.textContent = `Hidden layer ${idx + 1}`;
        const value = document.createElement('span');
        value.className = 'lc-count';
        const minus = mkBtn('−', `Fewer neurons in hidden layer ${idx + 1}`, () => resize(-1));
        const plus = mkBtn('+', `More neurons in hidden layer ${idx + 1}`, () => resize(1));
        const show = () => {
            const n = state.hiddenSizes[idx];
            value.textContent = String(n);
            minus.disabled = n <= LAYER_MIN;
            plus.disabled = n >= LAYER_MAX;
        };
        const resize = (by) => {
            state.hiddenSizes[idx] += by;
            show();
            freshNet();
            syncLink();
        };
        show();
        chip.append(label, minus, value, plus);
        box.append(chip);
    });
    $('add-layer').disabled = state.hiddenSizes.length >= 3;
    $('remove-layer').disabled = state.hiddenSizes.length <= 1;
}

// the 28x28 the network sees, as a png in MNIST's own convention: white ink on black
function exportPng() {
    const c = document.createElement('canvas');
    c.width = 28;
    c.height = 28;
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
        const v = Math.round(state.input[i] * 255);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
        img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    c.toBlob((blob) => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `digit-${$('pred').textContent}-28x28.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    }, 'image/png');
}

function mkBtn(text, label, fn) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'lc-btn';
    b.textContent = text;
    b.setAttribute('aria-label', label);
    b.addEventListener('click', fn);
    return b;
}

// ---------- user dataset ----------
function loadUserData() {
    try {
        const raw = localStorage.getItem(STORE_KEY);
        if (raw) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed.examples)) state.userData = cleanExamples(parsed.examples);
        }
    } catch { /* fresh start */ }
}

// keep only well-formed examples: a 0-9 label and 784 pixel values in 0..255
function cleanExamples(list) {
    return list.filter((e) => e && Number.isInteger(e.label) && e.label >= 0 && e.label <= 9
        && Array.isArray(e.px) && e.px.length === 784
        && e.px.every((v) => Number.isFinite(v) && v >= 0 && v <= 255)).slice(0, MAX_EXAMPLES);
}

function saveUserData() {
    try {
        localStorage.setItem(STORE_KEY, JSON.stringify({ v: 1, examples: state.userData }));
    } catch {
        $('data-note').textContent = 'This browser’s storage is full, so the last change was not saved. Export your digits and delete some.';
    }
}

function renderLabelPick() {
    const box = $('label-pick');
    box.textContent = '';
    for (let d = 0; d < 10; d++) {
        segButton(box, String(d), false, () => {
            state.pickedLabel = d;
            $('add-example').textContent = `Add drawing as ${d}`;
            updateAddButton();
        });
    }
}

function renderGallery() {
    const box = $('gallery');
    box.textContent = '';
    const byLabel = new Map();
    state.userData.forEach((ex, i) => {
        if (!byLabel.has(ex.label)) byLabel.set(ex.label, []);
        byLabel.get(ex.label).push({ ex, i });
    });
    for (let d = 0; d < 10; d++) {
        const list = byLabel.get(d) || [];
        if (!list.length) continue;
        const row = document.createElement('div');
        row.className = 'g-row';
        const label = document.createElement('span');
        label.className = 'g-label';
        label.textContent = String(d);
        label.title = `${list.length} of digit ${d}`;
        const thumbs = document.createElement('div');
        thumbs.className = 'g-thumbs';
        for (const { ex, i } of list) {
            const c = document.createElement('canvas');
            c.width = 28;
            c.height = 28;
            c.className = 'pix';
            const f = new Float32Array(784);
            for (let p = 0; p < 784; p++) f[p] = ex.px[p] / 255;
            drawHeat(c, f, 28, 28, { max: 1 });
            makeClickable(c, `Delete this ${d}`, () => {
                const place = [...box.querySelectorAll('canvas')].indexOf(c);
                state.userData.splice(i, 1);
                state.order = [];
                state.cursor = 0;
                saveUserData();
                renderGallery();
                updateStatus();
                updateStats();
                // keep the keyboard where it was
                const rest = box.querySelectorAll('canvas');
                if (rest.length) rest[Math.min(place, rest.length - 1)].focus({ preventScroll: true });
            });
            thumbs.append(c);
        }
        row.append(label, thumbs);
        box.append(row);
    }
    if (!state.userData.length) {
        const p = document.createElement('p');
        p.className = 'note';
        p.textContent = `Your digits appear here once you add them. ${CLICK} one to delete it.`;
        box.append(p);
    }
}

// ---------- status ----------
function updateStatus() {
    const n = state.userData.length;
    const you = n ? ` You have added ${n} ${n === 1 ? 'digit' : 'digits'}.` : '';
    const net = state.usingRef
        ? `The trained network gets ${(state.ref.meta.testAcc * 100).toFixed(1)}% of the test digits right.`
        : `This is your own network, after ${state.epoch} ${state.epoch === 1 ? 'epoch' : 'epochs'}.`;
    $('net-status').textContent = net + you;
    $('load-ref').disabled = state.usingRef;
}

function updateStats() {
    const acc = accChart.series[0].data;
    const uacc = userAccuracy();
    const rows = [
        ['Epochs', String(state.epoch)],
        ['Loss on the last batch', lastLoss == null ? '–' : lastLoss.toFixed(3)],
        ['Test accuracy', acc.length ? `${(acc[acc.length - 1] * 100).toFixed(1)}%` : '–'],
    ];
    if (uacc != null && state.source !== 'mnist') rows.push(['Accuracy on your digits', `${(uacc * 100).toFixed(0)}%`]);
    $('train-stats').replaceChildren(...rows.flatMap(([k, v]) => {
        const dt = document.createElement('dt');
        const dd = document.createElement('dd');
        dt.textContent = k;
        dd.textContent = v;
        return [dt, dd];
    }));
}

// ---------- wiring ----------
$('clear').addEventListener('click', () => draw.clear());
$('undo').addEventListener('click', () => draw.undo());
$('shuffle-samples').addEventListener('click', fillSamples);
$('show-logits').addEventListener('change', () => classify());

$('train').addEventListener('click', () => setPlaying(!state.playing));
$('step-epoch').addEventListener('click', () => setPlaying(true, true));
$('step-batch').addEventListener('click', stepBatch);
$('reset-net').addEventListener('click', freshNet);
$('load-ref').addEventListener('click', () => {
    buildRefNet();
    renderLayerEditor();
    syncLink();
});
$('pin-run').addEventListener('click', togglePin);
$('export-png').addEventListener('click', exportPng);
$('copy-link').addEventListener('click', () => copyLink($('copy-link'), linkHash()));

$('lr').addEventListener('change', (e) => {
    state.lr = parseFloat(e.target.value);
    // the curve only reaches 2.5 steps of the old rate, so measure it again
    probeLoss();
    centerStep();
    syncLink();
});
$('batch').addEventListener('change', (e) => { state.batch = parseInt(e.target.value, 10); syncLink(); });
$('source').addEventListener('change', (e) => {
    state.source = e.target.value;
    state.order = [];
    state.cursor = 0;
    updateStats();
});

$('add-layer').addEventListener('click', () => {
    if (state.hiddenSizes.length < 3) {
        state.hiddenSizes.push(8);
        renderLayerEditor();
        freshNet();
        syncLink();
    }
});
$('remove-layer').addEventListener('click', () => {
    if (state.hiddenSizes.length > 1) {
        state.hiddenSizes.pop();
        renderLayerEditor();
        freshNet();
        syncLink();
    }
});

bindKeys({
    t: () => $('train').click(),
    e: () => $('step-epoch').click(),
    b: () => $('step-batch').click(),
    p: () => $('replay-bp').click(),
    c: () => draw.clear(),
});

$('replay-bp').addEventListener('click', () => {
    if (!state.net.lastGrads) {
        $('train-note').textContent = 'There are no gradients to replay yet. Train at least one batch first.';
        return;
    }
    pipeline.startBackprop();
    // the diagram is a long way up from this button
    $('pipeline').scrollIntoView({ block: 'center', behavior: prefersReducedMotion() ? 'auto' : 'smooth' });
});

$('bowl-lr').addEventListener('input', drawBowl);

$('add-example').addEventListener('click', () => {
    if (state.pickedLabel == null || dataDraw.empty) return;
    const processed = dataDraw.input;
    const px = new Array(784);
    for (let p = 0; p < 784; p++) px[p] = Math.round(processed[p] * 255);
    if (state.userData.length >= MAX_EXAMPLES) {
        $('data-note').textContent = `${MAX_EXAMPLES} digits is the most this page keeps. Delete some first.`;
        return;
    }
    state.userData.push({ label: state.pickedLabel, px });
    $('data-note').textContent = `Added ${aDigit(state.pickedLabel)}. You have ${state.userData.length} in total.`;
    saveUserData();
    renderGallery();
    updateStatus();
    updateStats();
    dataDraw.clear();
});

$('data-clear').addEventListener('click', () => dataDraw.clear());
$('data-undo').addEventListener('click', () => dataDraw.undo());

// deleting a whole hand-drawn dataset takes two clicks
let confirmTimer = 0;
$('clear-data').addEventListener('click', (e) => {
    const btn = e.currentTarget;
    if (!state.userData.length) return;
    if (!confirmTimer) {
        btn.textContent = `Press again to delete all ${state.userData.length}`;
        confirmTimer = setTimeout(() => {
            confirmTimer = 0;
            btn.textContent = 'Delete all';
        }, 3000);
        return;
    }
    clearTimeout(confirmTimer);
    confirmTimer = 0;
    btn.textContent = 'Delete all';
    state.userData = [];
    state.order = [];
    state.cursor = 0;
    $('data-note').textContent = 'All your digits are deleted.';
    saveUserData();
    renderGallery();
    updateStatus();
    updateStats();
});

$('export-data').addEventListener('click', () => {
    const io = $('data-io');
    io.hidden = false;
    io.value = JSON.stringify({ v: 1, examples: state.userData });
    io.select();
    $('data-note').textContent = 'Copy this text and keep it somewhere. Import reads it back.';
});

$('import-data').addEventListener('click', () => {
    const io = $('data-io');
    if (io.hidden) {
        io.hidden = false;
        io.value = '';
        io.placeholder = 'Paste exported digits here, then press Import again';
        io.focus();
        return;
    }
    try {
        const parsed = JSON.parse(io.value);
        if (!Array.isArray(parsed.examples)) throw new Error('bad shape');
        const clean = cleanExamples(parsed.examples);
        const skipped = parsed.examples.length - clean.length;
        state.userData = clean;
        state.order = [];
        state.cursor = 0;
        io.hidden = true;
        $('data-note').textContent = `Imported ${clean.length} ${clean.length === 1 ? 'digit' : 'digits'}.`
            + (skipped > 0 ? ` Skipped ${skipped} that were damaged or over the limit of ${MAX_EXAMPLES}.` : '');
        saveUserData();
        renderGallery();
        updateStatus();
        updateStats();
    } catch {
        $('data-note').textContent = 'That text is not an export from this page.';
    }
});


// a theme switch repaints every canvas in the new palette
onThemeChange(() => {
    if (!state.net) return;
    repaintHeatmaps();
    draw.render();
    dataDraw.render();
    lossChart.draw();
    accChart.draw();
    drawBowl();
    pipeline.draw();
});
