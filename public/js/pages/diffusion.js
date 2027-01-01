import { fetchWeights } from '../engine/weights.js';
import { fetchDataset } from '../engine/mnist.js';
import { MLP } from '../engine/mlp.js';
import { makeSchedule, forwardNoise, tEmbed, createSampler } from '../engine/diffusion.js';
import { mulberry32, fillGaussian } from '../engine/rng.js';
import { drawSignedImage, drawHeat, repaintHeatmaps, forgetHeat } from '../ui/heat.js?v=10';
import { tokens, withAlpha, classColors, onThemeChange } from '../ui/theme.js?v=10';
import { DrawBox } from '../ui/drawbox.js?v=10';
import { fillDigits } from '../ui/inputpanel.js?v=10';
import { buildLink, putLinkInBar, copyLink } from '../ui/link.js?v=10';
import { fit, axes, keepDrawn, pixelAxes, mono } from '../ui/plot.js?v=10';
import { createImageSampler } from './diffusion-i2i.js?v=10';
import { aDigit, buildBrushPicker, segButton, showLoadError } from '../ui/controls.js?v=10';
import { bindKeys } from '../ui/keys.js?v=10';

const $ = (id) => document.getElementById(id);

// the class the model trains on when it is shown no label at all
const NULL_CLASS = 10;
const GRID_N = 9;

// one decimal place more or less, with a proper minus sign
const number = (v, places = 2) => v.toFixed(places).replace('-', '−');

const state = {
    meta: null,
    denoiser: null,
    ce: null,
    alphaBar: null,
    enc: null,
    dec: null,
    test: null,
    // forward tab
    fwdX0: new Float32Array(784),
    fwdEps: fillGaussian(new Float32Array(784), mulberry32(1234)),
    // reverse tab
    classIdx: 3,
    sampler: null,
    playing: false,
    lastStep: 0,
    stepMs: 90,
    plannedSteps: 30,
    curFrame: -1,
    revDraw: null,
    gridRun: null,
    // latent tab
    latentPoints: null,
    z: [0, 0],
    zA: null,
    zB: null,
    latDraw: null,
};

// ---------- boot ----------
(async function boot() {
    const fill = $('load-fill');
    const text = $('load-text');
    try {
        const seen = [0, 0, 0];
        const track = (i) => (got, total) => {
            seen[i] = total ? got / total : 0;
            const pct = Math.round(((seen[0] + seen[1] + seen[2]) / 3) * 100);
            fill.style.width = `${pct}%`;
            text.textContent = `Loading digits and models, ${pct}%`;
        };
        const [dw, aw, test] = await Promise.all([
            fetchWeights('./data/weights/diffusion-ref.bin', track(0)),
            fetchWeights('./data/weights/ae-ref.bin', track(1)),
            fetchDataset('./data/mnist-test.bin', track(2)),
        ]);
        state.meta = dw.meta;
        state.size = Object.values(dw.tensors).reduce((n, t) => n + t.data.length, 0);
        state.denoiser = new MLP(dw.meta.sizes, { task: 'regress', hidden: dw.meta.hidden }, mulberry32(1))
            .loadTensors(dw.tensors);
        state.ce = dw.tensors.ce.data;
        state.alphaBar = makeSchedule(dw.meta.T);
        state.enc = new MLP(aw.meta.encSizes, { task: 'regress' }, mulberry32(2)).loadTensors(aw.tensors, 'enc_');
        state.dec = new MLP(aw.meta.decSizes, { task: 'regress' }, mulberry32(3)).loadTensors(aw.tensors, 'dec_');
        state.test = test;
    } catch (err) {
        showLoadError(text, err);
        throw err;
    }
    $('loader').classList.add('done');
    $('net-status').textContent = `${state.size.toLocaleString('en-US')} parameters. In testing, the network from the CNN page `
        + `recognized ${(state.meta.cnnAgreement * 100).toFixed(0)}% of the digits it made.`;

    buildTabs();
    buildForward();
    const shared = readLinkState();
    buildReverse();
    buildLatent();
    // someone opened a shared link: grow the digit they were looking at
    if (shared) $('generate').click();
    requestAnimationFrame(loop);
})();

// ---------- tabs ----------
function buildTabs() {
    const tabs = [...document.querySelectorAll('.tab-row .seg-btn')];
    tabs.forEach((b, i) => {
        b.addEventListener('keydown', (e) => {
            const to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[e.key];
            if (to == null) return;
            e.preventDefault();
            const next = tabs[(to + tabs.length) % tabs.length];
            next.focus();
            next.click();
        });
        b.addEventListener('click', () => {
            tabs.forEach((x) => {
                x.classList.toggle('is-active', x === b);
                x.setAttribute('aria-selected', String(x === b));
                x.tabIndex = x === b ? 0 : -1;
            });
            const onDiffusion = b.dataset.tab === 'diffusion';
            $('tab-diffusion').hidden = !onDiffusion;
            $('tab-latent').hidden = onDiffusion;
            // nothing should keep stepping in a panel nobody can see
            if (!onDiffusion) {
                stopPlayback();
                cancelGrid();
            }
        });
    });
}

// ---------- the denoiser wrappers ----------
function predictX0(xt, t, cls) {
    const meta = state.meta;
    const input = new Float32Array(meta.sizes[0]);
    input.set(xt, 0);
    input.set(tEmbed(t, meta.tDim), 784);
    input.set(state.ce.subarray(cls * meta.cDim, (cls + 1) * meta.cDim), 784 + meta.tDim);
    const out = state.denoiser.predict(input);
    const x0 = new Float32Array(784);
    for (let i = 0; i < 784; i++) x0[i] = Math.min(1, Math.max(-1, out[i]));
    return x0;
}

function predictEps(xt, t, cls) {
    const x0 = predictX0(xt, t, cls);
    const sa = Math.sqrt(state.alphaBar[t]);
    const sb = Math.sqrt(1 - state.alphaBar[t]);
    const eps = new Float32Array(784);
    for (let i = 0; i < 784; i++) eps[i] = (xt[i] - sa * x0[i]) / sb;
    return eps;
}

// ---------- forward tab ----------
function buildForward() {
    fillDigits($('fwd-samples'), state.test, {
        seed: 77,
        label: (d) => `Add noise to ${aDigit(d)}`,
        onPick: (img) => {
            for (let p = 0; p < 784; p++) state.fwdX0[p] = img[p] * 2 - 1;
            drawForward();
        },
    });
    // default: first sample
    const first = state.test.image(0);
    for (let p = 0; p < 784; p++) state.fwdX0[p] = first[p] * 2 - 1;

    $('fwd-t').addEventListener('input', drawForward);
    drawForward();
    keepDrawn($('schedule'), drawSchedule);
}

function drawForward() {
    const t = parseInt($('fwd-t').value, 10);
    $('fwd-t-out').textContent = String(t);
    const abar = state.alphaBar[t];
    const xt = forwardNoise(state.fwdX0, state.fwdEps, abar);
    drawSignedImage($('fwd-x0'), state.fwdX0, 28, 28);
    drawSignedImage($('fwd-xt'), xt, 28, 28);
    $('fwd-math').innerHTML = `<i>x<sub>t</sub></i> = √<i>ᾱ</i> <i>x</i><sub>0</sub> + √(1 − <i>ᾱ</i>) <i>ε</i><br>`
        + `= <b>${Math.sqrt(abar).toFixed(3)}</b> <i>x</i><sub>0</sub> + <b>${Math.sqrt(1 - abar).toFixed(3)}</b> <i>ε</i>`;
    drawSchedule();
}

function drawSchedule() {
    const c = fit($('schedule'));
    if (!c) return;
    const { ctx } = c;
    const t = tokens();
    const T = state.meta.T;
    const at = parseInt($('fwd-t').value, 10);
    const { xAt, yAt, left, bottom } = axes(c, {
        x: { min: 0, max: T, ticks: [0, 50, 100, 150, 200], label: 'step t' },
        y: { min: 0, max: 1, ticks: [0, 0.5, 1], format: (v) => `${v * 100}%`, label: 'image left' },
    });
    // where the slider is, read off both axes
    ctx.strokeStyle = t.muted;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(left, yAt(state.alphaBar[at]));
    ctx.lineTo(xAt(at), yAt(state.alphaBar[at]));
    ctx.lineTo(xAt(at), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.strokeStyle = t.mark;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let step = 0; step <= T; step++) ctx.lineTo(xAt(step), yAt(state.alphaBar[step]));
    ctx.stroke();
    ctx.fillStyle = t.ink;
    ctx.beginPath();
    ctx.arc(xAt(at), yAt(state.alphaBar[at]), 5, 0, Math.PI * 2);
    ctx.fill();
}

// ---------- reverse tab ----------
function buildReverse() {
    const box = $('class-pick');
    for (let d = 0; d <= NULL_CLASS; d++) {
        const b = segButton(box, d === NULL_CLASS ? 'Any' : String(d), d === state.classIdx, () => {
            state.classIdx = d;
            syncGuidance();
            writeLinkState();
        });
        b.title = d === NULL_CLASS ? 'No digit in particular' : `Make ${aDigit(d)}`;
    }
    syncGuidance();

    $('guide').addEventListener('input', (e) => {
        $('guide-out').textContent = parseFloat(e.target.value).toFixed(1);
        writeLinkState();
    });
    $('seed').addEventListener('input', (e) => {
        $('seed-out').textContent = e.target.value;
        syncStart();
        writeLinkState();
    });
    $('rev-steps').addEventListener('change', writeLinkState);
    $('copy-link').addEventListener('click', () => copyLink($('copy-link'), linkHash()));
    $('rev-speed').addEventListener('input', (e) => {
        state.stepMs = parseInt(e.target.value, 10);
        $('speed-out').textContent = e.target.value;
    });
    $('generate').addEventListener('click', () => {
        cancelGrid();
        startSampler();
        state.playing = true;
        $('generate').textContent = 'Restart';
    });
    $('rev-step').addEventListener('click', () => {
        cancelGrid();
        if (!state.sampler || state.sampler.done) startSampler();
        stopPlayback();
        doStep();
    });
    $('grid-run').addEventListener('click', runGrid);
    $('film').addEventListener('keydown', (e) => {
        if (!state.sampler || !state.sampler.history.length) return;
        const last = state.sampler.history.length - 1;
        let i = state.curFrame;
        if (e.key === 'ArrowLeft') i--;
        else if (e.key === 'ArrowRight') i++;
        else if (e.key === 'Home') i = 0;
        else if (e.key === 'End') i = last;
        else return;
        e.preventDefault();
        renderFrame(Math.max(0, Math.min(last, i)));
    });

    // img2img: an optional starting image instead of pure noise
    state.revDraw = new DrawBox($('rev-draw'), { onchange: syncStart });
    buildBrushPicker($('rev-brush'), (sigma) => state.revDraw.setBrush(sigma));
    $('rev-draw-clear').addEventListener('click', () => state.revDraw.clear());
    $('rev-draw-undo').addEventListener('click', () => state.revDraw.undo());
    $('strength').addEventListener('input', syncStart);

    syncStart();

    // only while the diffusion tab is the one showing
    const onTab = (fn) => () => { if (!$('tab-diffusion').hidden) fn(); };
    bindKeys({
        g: onTab(() => $('generate').click()),
        s: onTab(() => $('rev-step').click()),
        x: onTab(() => $('grid-run').click()),
    });
}

// ---------- shareable settings ----------
// The reverse run is deterministic given class, seed, steps and guidance, so
// those four in the URL hash reproduce the exact same digit for anyone.
function readLinkState() {
    const q = new URLSearchParams(location.hash.slice(1));
    const int = (key, lo, hi) => {
        const v = parseInt(q.get(key), 10);
        return Number.isInteger(v) && v >= lo && v <= hi ? v : null;
    };
    const digit = int('digit', 0, NULL_CLASS);
    if (digit != null) state.classIdx = digit;
    const seed = int('seed', 1, 99);
    if (seed != null) {
        $('seed').value = String(seed);
        $('seed-out').textContent = String(seed);
    }
    const steps = q.get('steps');
    if ([...$('rev-steps').options].some((o) => o.value === steps)) $('rev-steps').value = steps;
    const guide = parseFloat(q.get('guidance'));
    if (Number.isFinite(guide) && guide >= 0 && guide <= 4) {
        $('guide').value = String(Math.round(guide * 2) / 2);
        $('guide-out').textContent = parseFloat($('guide').value).toFixed(1);
    }
    return digit != null;
}

function linkHash() {
    return buildLink({
        digit: state.classIdx,
        seed: $('seed').value,
        steps: $('rev-steps').value,
        guidance: $('guide').value,
    });
}

function writeLinkState() {
    putLinkInBar(linkHash());
}

// guidance amplifies (class - null); with the null class picked there is
// nothing to contrast against, so the slider has no meaning.
function syncGuidance() {
    const off = state.classIdx === NULL_CLASS;
    $('guide').disabled = off;
    $('guide-field').classList.toggle('is-off', off);
    $('any-note').hidden = !off;
}

function tStartFromStrength() {
    const T = state.meta.T;
    const strength = parseFloat($('strength').value);
    return Math.max(1, Math.min(T, Math.round(strength * T)));
}

// Build the image the reverse run will start from: pure noise, or the user's
// drawing pushed to t = strength*T along the real forward schedule.
function buildStart(seed) {
    const noise = fillGaussian(new Float32Array(784), mulberry32(seed));
    if (!state.revDraw || state.revDraw.empty) return { xStart: noise, tStart: state.meta.T, drawn: false };
    const clean = state.revDraw.input;
    const x0 = new Float32Array(784);
    for (let i = 0; i < 784; i++) x0[i] = clean[i] * 2 - 1;
    const tStart = tStartFromStrength();
    return { xStart: forwardNoise(x0, noise, state.alphaBar[tStart]), tStart, drawn: true };
}

function makeSampler(seed) {
    const steps = parseInt($('rev-steps').value, 10);
    const guidance = parseFloat($('guide').value);
    const start = buildStart(seed);
    if (!start.drawn) {
        return createSampler(predictEps, {
            T: state.meta.T,
            steps,
            classIdx: state.classIdx,
            guidance,
            seed,
        });
    }
    return createImageSampler(predictEps, {
        T: state.meta.T,
        tStart: start.tStart,
        steps,
        classIdx: state.classIdx,
        guidance,
        xStart: start.xStart,
    });
}

function startSampler() {
    state.plannedSteps = parseInt($('rev-steps').value, 10);
    state.sampler = makeSampler(parseInt($('seed').value, 10));
    state.curFrame = -1;
    $('film').textContent = '';
}

// Show the exact image the next run would begin from, and the arithmetic
// that produced it.
function syncStart() {
    const T = state.meta.T;
    const strength = parseFloat($('strength').value);
    $('strength-out').textContent = strength.toFixed(2);
    const drawn = state.revDraw && !state.revDraw.empty;
    if (!drawn) {
        $('i2i-math').innerHTML = `The box is empty, so a run starts from pure noise at <i>t</i> = ${T}.`;
    } else {
        const tStart = tStartFromStrength();
        const abar = state.alphaBar[tStart];
        $('i2i-math').innerHTML = `The run starts at <i>t</i> = <b>${tStart}</b> from `
            + `<b>${Math.sqrt(abar).toFixed(3)}</b> × your drawing + <b>${Math.sqrt(1 - abar).toFixed(3)}</b> × noise.`;
    }
    if (state.playing) return;
    const start = buildStart(parseInt($('seed').value, 10));
    drawSignedImage($('rev-xt'), start.xStart, 28, 28);
    $('rev-cap').innerHTML = drawn
        ? '<i>x<sub>t</sub></i>, your drawing with noise, where the run will start'
        : '<i>x<sub>t</sub></i>, the pure noise the run will start from';
}

function stopPlayback() {
    state.playing = false;
    $('generate').textContent = 'Generate';
}

// ---------- 3x3 grid ----------
function cancelGrid() {
    if (!state.gridRun) return;
    state.gridRun.cancelled = true;
    state.gridRun = null;
}

function runGrid() {
    cancelGrid();
    stopPlayback();
    const base = parseInt($('seed').value, 10);
    const box = $('grid');
    box.textContent = '';
    $('grid-wrap').hidden = false;
    const cells = [];
    for (let k = 0; k < GRID_N; k++) {
        const c = document.createElement('canvas');
        c.width = 28;
        c.height = 28;
        c.className = 'pix is-pending';
        box.append(c);
        cells.push(c);
    }
    const label = state.classIdx === NULL_CLASS ? 'any digit' : aDigit(state.classIdx);
    $('grid-note').textContent = `Nine full runs asking for ${label}, with seeds ${base} to ${base + GRID_N - 1}. `
        + 'The model and settings are the same. All that differs is the noise each one started from.';
    const run = { cancelled: false, k: 0, sampler: null, base, cells };
    state.gridRun = run;
    pumpGrid(run);
}

// Run the grid a slice at a time so the page keeps responding. Each frame
// spends a fixed budget stepping the current sample, then yields.
function pumpGrid(run) {
    if (run.cancelled || state.gridRun !== run) return;
    if (!run.sampler) run.sampler = makeSampler(run.base + run.k);
    const until = performance.now() + 12;
    while (!run.sampler.done && performance.now() < until) run.sampler.step();
    if (run.sampler.done) {
        const last = run.sampler.history[run.sampler.history.length - 1];
        if (last) {
            drawSignedImage(run.cells[run.k], last.x0Hat, 28, 28);
            run.cells[run.k].classList.remove('is-pending');
        }
        run.sampler = null;
        run.k++;
        if (run.k >= GRID_N) {
            state.gridRun = null;
            return;
        }
    }
    requestAnimationFrame(() => pumpGrid(run));
}

function doStep() {
    if (!state.sampler) return;
    const rec = state.sampler.step();
    if (!rec) {
        stopPlayback();
        return;
    }
    renderFrame(state.sampler.history.length - 1);
    // film thumbnail
    const c = document.createElement('canvas');
    c.width = 28;
    c.height = 28;
    c.className = 'pix';
    drawSignedImage(c, rec.xt, 28, 28);
    const frameIdx = state.sampler.history.length - 1;
    c.addEventListener('pointerenter', () => renderFrame(frameIdx));
    $('film').append(c);
    [...$('film').children].forEach((x, i) => x.classList.toggle('is-cur', i === frameIdx));
}

function renderFrame(i) {
    if (!state.sampler) return;
    const rec = state.sampler.history[i];
    if (!rec) return;
    state.curFrame = i;
    drawSignedImage($('rev-xt'), rec.xt, 28, 28);
    drawSignedImage($('rev-x0'), rec.x0Hat, 28, 28);
    drawSignedImage($('rev-eps'), rec.epsHat, 28, 28);
    $('rev-cap').innerHTML = `<i>x<sub>t</sub></i> after step ${i + 1} of ${state.plannedSteps}, <i>t</i> = ${rec.tPrev}`;
    [...$('film').children].forEach((x, k) => x.classList.toggle('is-cur', k === i));
}

// ---------- latent tab ----------
function buildLatent() {
    state.latDraw = new DrawBox($('lat-draw'), {
        onchange() {
            const { input } = state.latDraw;
            const z = state.enc.predict(input);
            state.z = [z[0], z[1]];
            $('lat-z').innerHTML = state.latDraw.empty ? NO_Z
                : `<i>z</i> = (<b>${number(z[0])}</b>, <b>${number(z[1])}</b>)`;
            showRecon(input, decodeAt(z[0], z[1]));
            drawLatentMap();
        },
    });
    $('lat-clear').addEventListener('click', () => state.latDraw.clear());
    $('lat-undo').addEventListener('click', () => state.latDraw.undo());
    buildBrushPicker($('lat-brush'), (sigma) => state.latDraw.setBrush(sigma));

    pixelAxes($('lat-draw'), 28, 7);
    $('lat-z').innerHTML = NO_Z;

    const fillStrip = () => fillDigits($('lat-samples'), state.test, {
        label: (d) => `Load a test digit: ${d}`,
        onPick: (img) => state.latDraw.setValue(img),
    });
    $('lat-shuffle').addEventListener('click', fillStrip);
    fillStrip();

    // encode the whole test set for the scatter, in chunks to keep the page alive
    state.latentPoints = [];
    const x = new Float32Array(784);
    let i = 0;
    const chunk = () => {
        const until = Math.min(state.test.count, i + 100);
        for (; i < until; i++) {
            const z = state.enc.predict(state.test.image(i, x));
            state.latentPoints.push([z[0], z[1], state.test.labels[i]]);
        }
        drawLatentMap();
        if (i < state.test.count) setTimeout(chunk, 0);
    };
    chunk();

    const map = $('lat-map');
    let dragging = false;
    const pick = (e) => {
        if (!latentFrame) return;
        const r = map.getBoundingClientRect();
        const b = latentBounds();
        const f = latentFrame;
        const across = Math.max(0, Math.min(1, (e.clientX - r.left - f.left) / (f.right - f.left)));
        const down = Math.max(0, Math.min(1, (e.clientY - r.top - f.top) / (f.bottom - f.top)));
        const z0 = b.x0 + across * (b.x1 - b.x0);
        const z1 = b.y1 - down * (b.y1 - b.y0);
        state.z = [z0, z1];
        decodeAt(z0, z1);
        drawLatentMap();
    };
    map.addEventListener('pointerdown', (e) => {
        dragging = true;
        try { map.setPointerCapture(e.pointerId); } catch { /* synthetic pointers */ }
        pick(e);
    });
    map.addEventListener('pointermove', (e) => { if (dragging) pick(e); });
    map.addEventListener('pointerup', () => { dragging = false; });
    map.addEventListener('pointercancel', () => { dragging = false; });
    map.addEventListener('keydown', (e) => {
        const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
        const dir = dirs[e.key];
        if (!dir) return;
        e.preventDefault();
        const b = latentBounds();
        const stepX = (b.x1 - b.x0) * (e.shiftKey ? 0.1 : 0.02);
        const stepY = (b.y1 - b.y0) * (e.shiftKey ? 0.1 : 0.02);
        const z0 = Math.max(b.x0, Math.min(b.x1, state.z[0] + dir[0] * stepX));
        const z1 = Math.max(b.y0, Math.min(b.y1, state.z[1] + dir[1] * stepY));
        state.z = [z0, z1];
        decodeAt(z0, z1);
        drawLatentMap();
    });

    $('set-a').addEventListener('click', () => { state.zA = state.z.slice(); lerpMove(); });
    $('set-b').addEventListener('click', () => { state.zB = state.z.slice(); lerpMove(); });
    $('lerp').addEventListener('input', lerpMove);

    keepDrawn(map, drawLatentMap);
    decodeAt(0, 0);
    showRecon(null, null);
    lerpMove();
}

function lerpMove() {
    const missing = [!state.zA && 'A', !state.zB && 'B'].filter(Boolean);
    $('lerp').disabled = missing.length > 0;
    $('lerp-field').classList.toggle('is-off', missing.length > 0);
    $('lerp-note').textContent = missing.length
        ? `Move the ring somewhere and set ${missing.join(', then do the same for ')}.`
        : 'The model never trained on the points in between, yet most of them decode to something like a digit.';
    if (missing.length) {
        drawLatentMap();
        return;
    }
    const f = $('lerp').value / 100;
    const z0 = state.zA[0] + f * (state.zB[0] - state.zA[0]);
    const z1 = state.zA[1] + f * (state.zB[1] - state.zA[1]);
    state.z = [z0, z1];
    decodeAt(z0, z1);
    drawLatentMap();
}

function decodeAt(z0, z1) {
    const out = state.dec.predict(Float32Array.from([z0, z1]));
    const img = new Float32Array(784);
    for (let i = 0; i < 784; i++) img[i] = Math.min(1, Math.max(0, out[i]));
    drawHeat($('lat-out'), img, 28, 28, { max: 1 });
    $('dec-z').innerHTML = `Decoded from (<b>${number(z0)}</b>, <b>${number(z1)}</b>)`;
    return img;
}

// The round trip: what the decoder rebuilds from the drawing's own z, and how
// far off it is per pixel.
function showRecon(input, recon) {
    const canvas = $('lat-recon');
    if (state.latDraw.empty) {
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
        forgetHeat(canvas);
        $('recon-mse').textContent = 'What the decoder makes of your drawing appears here.';
        return;
    }
    drawHeat(canvas, recon, 28, 28, { max: 1 });
    let se = 0;
    for (let i = 0; i < 784; i++) {
        const d = recon[i] - input[i];
        se += d * d;
    }
    $('recon-mse').innerHTML = `What came back. Mean squared error <b>${(se / 784).toFixed(3)}</b> per pixel.`;
}

const NO_Z = 'Draw a digit to see its two numbers.';
let latentFrame = null;      // where the plot sits inside its canvas
let latentBoundsCache = null;
function latentBounds() {
    if (latentBoundsCache && latentBoundsCache.n === state.latentPoints.length) return latentBoundsCache;
    let x0 = -1, x1 = 1, y0 = -1, y1 = 1;
    for (const [x, y] of state.latentPoints) {
        x0 = Math.min(x0, x); x1 = Math.max(x1, x);
        y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
    const padX = (x1 - x0) * 0.06;
    const padY = (y1 - y0) * 0.06;
    latentBoundsCache = { x0: x0 - padX, x1: x1 + padX, y0: y0 - padY, y1: y1 + padY, n: state.latentPoints.length };
    return latentBoundsCache;
}

function drawLatentMap() {
    const c = fit($('lat-map'));
    if (!c) return;
    const { ctx } = c;
    const b = latentBounds();
    const colors = classColors();
    const t = tokens();
    latentFrame = axes(c, {
        x: { min: b.x0, max: b.x1, label: 'first number' },
        y: { min: b.y0, max: b.y1, label: 'second number' },
    });
    const { xAt, yAt } = latentFrame;

    ctx.globalAlpha = 0.7;
    for (const [x, y, label] of state.latentPoints) {
        ctx.fillStyle = colors[label];
        ctx.beginPath();
        ctx.arc(xAt(x), yAt(y), 2.6, 0, Math.PI * 2);
        ctx.fill();
    }
    ctx.globalAlpha = 1;

    // each digit is named in the middle of its own dots
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.lineJoin = 'round';
    for (let d = 0; d < 10; d++) {
        const mine = state.latentPoints.filter((p) => p[2] === d);
        if (!mine.length) continue;
        const middle = (k) => mine.map((p) => p[k]).sort((p, q) => p - q)[mine.length >> 1];
        ctx.font = mono(20, 700);
        ctx.strokeStyle = t.bg;
        ctx.lineWidth = 5;
        ctx.strokeText(String(d), xAt(middle(0)), yAt(middle(1)));
        ctx.fillStyle = colors[d];
        ctx.fillText(String(d), xAt(middle(0)), yAt(middle(1)));
    }

    // the walk from A to B
    if (state.zA && state.zB) {
        ctx.strokeStyle = withAlpha(t.ink, 0.6);
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(xAt(state.zA[0]), yAt(state.zA[1]));
        ctx.lineTo(xAt(state.zB[0]), yAt(state.zB[1]));
        ctx.stroke();
        ctx.setLineDash([]);
    }
    ctx.font = mono(13, 700);
    for (const [name, z] of [['A', state.zA], ['B', state.zB]]) {
        if (!z) continue;
        ctx.fillStyle = t.ink;
        ctx.beginPath();
        ctx.arc(xAt(z[0]), yAt(z[1]), 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillText(name, xAt(z[0]), yAt(z[1]) - 16);
    }

    // the point being decoded
    ctx.strokeStyle = t.bg;
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.arc(xAt(state.z[0]), yAt(state.z[1]), 9, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = t.ink;
    ctx.lineWidth = 2.5;
    ctx.stroke();
}

// ---------- loop ----------
function loop(now) {
    if (state.playing && state.sampler && now - state.lastStep > state.stepMs) {
        state.lastStep = now;
        doStep();
    }
    requestAnimationFrame(loop);
}

// a theme switch repaints every canvas in the new palette; the thumbnails,
// film and grid come back through the heatmap registry
onThemeChange(() => {
    if (!state.meta) return;
    repaintHeatmaps();
    state.revDraw.render();
    state.latDraw.render();
    drawSchedule();
    drawLatentMap();
});
