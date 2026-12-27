import figures from './home-figures.js?v=3';
import { tokens, hexToRgb, withAlpha, onThemeChange } from '../ui/theme.js?v=3';
import { fit, keepDrawn, sans, serif } from '../ui/plot.js?v=3';

const $ = (id) => document.getElementById(id);
const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
const signedBytes = (b64) => new Int8Array(bytes(b64).buffer);

const tile = document.createElement('canvas');

// a w x h block of 0..1 values (or -1..1 when signed), drawn as square pixels
function image(ctx, values, w, h, x, y, size, signed = false) {
    const t = tokens();
    const [bg, ink, pos, neg] = [t.bg, t.ink, t.ok, t.err].map(hexToRgb);
    tile.width = w;
    tile.height = h;
    const tctx = tile.getContext('2d');
    const img = tctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
        const v = values[i];
        const to = !signed ? ink : v >= 0 ? pos : neg;
        for (let c = 0; c < 3; c++) img.data[i * 4 + c] = bg[c] + (to[c] - bg[c]) * Math.min(1, Math.abs(v));
        img.data[i * 4 + 3] = 255;
    }
    tctx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tile, x, y, size, size);
    ctx.strokeStyle = t.borderStrong;
    ctx.lineWidth = 1;
    ctx.strokeRect(x - 0.5, y - 0.5, size + 1, size + 1);
}

const unit = (b64) => Array.from(bytes(b64), (v) => v / 255);
const percent = (p) => `${Math.round(p * 100)}%`;

// ---------- perceptron: from the pixels themselves to ten bars ----------
const mlp = {
    ...figures.mlp,
    input: unit(figures.mlp.input),
    hidden: figures.mlp.hidden.map(unit),
    signals: figures.mlp.signals.map((s) => Array.from(signedBytes(s), (v) => v / 127)),
};

function drawMlp() {
    const c = fit($('fig-mlp'));
    if (!c) return;
    const { ctx, w, h } = c;
    const t = tokens();
    const narrow = w < 560;
    const side = narrow ? 92 : Math.min(230, w * 0.27);
    const top = (h - side) / 2;
    const barRoom = narrow ? 74 : 160;
    const xOut = w - barRoom - 22;
    const x1 = side + (xOut - side) * (narrow ? 0.42 : 0.4);
    const x2 = side + (xOut - side) * 0.72;
    const cols = [[x1, mlp.hidden[0]], [x2, mlp.hidden[1]], [xOut, mlp.out]];
    const yOf = (count, i) => h / 2 + (i - (count - 1) / 2) * Math.min(narrow ? 26 : 30, (h - 16) / count);
    const radius = (count) => Math.min(narrow ? 5 : 7.5, ((h - 16) / count) * 0.4);

    image(ctx, mlp.input, 28, 28, 1, top, side);

    const line = (xa, ya, xb, yb, v) => {
        const m = Math.abs(v);
        ctx.strokeStyle = withAlpha(v >= 0 ? t.ok : t.err, 0.12 + 0.85 * m);
        ctx.lineWidth = 0.5 + 2.2 * m;
        ctx.beginPath();
        ctx.moveTo(xa, ya);
        ctx.lineTo(xb, yb);
        ctx.stroke();
    };
    const px = side / 28;
    mlp.first.forEach((pulls, j) => {
        // a neuron that stayed at zero has nothing to show for its pulls
        const awake = 0.25 + 0.75 * mlp.hidden[0][j];
        for (const [i, v] of pulls) {
            line(1 + ((i % 28) + 0.5) * px, top + (Math.floor(i / 28) + 0.5) * px, x1, yOf(32, j), v * awake);
        }
    });
    for (const l of [0, 1]) {
        const [xa, from] = cols[l];
        const [xb, to] = cols[l + 1];
        mlp.signals[l].forEach((v, k) => {
            const i = k % from.length;
            const j = Math.floor(k / from.length);
            if (Math.abs(v) > 0.02) line(xa, yOf(from.length, i), xb, yOf(to.length, j), v);
        });
    }
    for (const [x, vals] of cols) {
        const r = radius(vals.length);
        vals.forEach((v, i) => {
            ctx.beginPath();
            ctx.arc(x, yOf(vals.length, i), r, 0, Math.PI * 2);
            ctx.fillStyle = t.page;
            ctx.fill();
            ctx.fillStyle = withAlpha(t.ink, v);
            ctx.fill();
            ctx.strokeStyle = t.muted;
            ctx.lineWidth = 1;
            ctx.stroke();
        });
    }
    const best = mlp.out.indexOf(Math.max(...mlp.out));
    const xBar = xOut + 38;
    ctx.textBaseline = 'middle';
    mlp.out.forEach((p, i) => {
        const y = yOf(10, i);
        ctx.textAlign = 'center';
        ctx.font = sans(15, i === best ? 600 : 400);
        ctx.fillStyle = i === best ? t.textBright : t.muted;
        ctx.fillText(String(i), xOut + 22, y + 1);
        const len = p * (barRoom - 58);
        ctx.fillStyle = i === best ? t.ink : t.faint;
        ctx.fillRect(xBar, y - 7, Math.max(1, len), 14);
        if (p >= 0.01) {
            ctx.textAlign = 'left';
            ctx.fillStyle = i === best ? t.textBright : t.muted;
            ctx.fillText(percent(p), xBar + len + 6, y + 1);
        }
    });
}

// ---------- convnet: the digit, then each kernel over its map ----------
const cnn = { ...figures.cnn, input: unit(figures.cnn.input), maps: unit(figures.cnn.maps) };

function drawCnn() {
    const c = fit($('fig-cnn'));
    if (!c) return;
    const { ctx, w, h } = c;
    const gap = w < 420 ? 7 : 10;
    // two rows of kernel + map have to fit the height, five columns the width
    const map = Math.floor(Math.min((h - 14) / 2 / 1.42, (w * 0.68 - 4 * gap) / 4));
    const kernel = Math.round(map * 0.3);
    const x0 = w - 4 * map - 3 * gap - 1;
    const digit = Math.min(h - 2, x0 - gap * 2.4);
    image(ctx, cnn.input, 28, 28, 1, Math.round((h - digit) / 2), digit);
    const rowH = kernel + 5 + map;
    for (let k = 0; k < 8; k++) {
        const x = x0 + (k % 4) * (map + gap);
        const y = 1 + Math.floor(k / 4) * (h - rowH - 2);
        const weights = cnn.kernels.slice(k * 9, k * 9 + 9);
        const peak = Math.max(...weights.map(Math.abs));
        image(ctx, weights.map((v) => v / peak), 3, 3, x, y, kernel, true);
        image(ctx, cnn.maps.slice(k * 676, (k + 1) * 676), 26, 26, x, y + kernel + 5, map);
    }
}

// ---------- transformer: arcs over a line of text ----------
function drawTransformer() {
    const c = fit($('fig-transformer'));
    if (!c) return;
    const { ctx, w, h } = c;
    const t = tokens();
    const { text, attention, next } = figures.transformer;
    // a phone only has room for the second half of the line
    const from = w < 480 ? text.indexOf('parting') : 0;
    const shown = text.slice(from);
    const slot = w - (w < 480 ? 92 : 118);
    ctx.font = serif(100);
    const px = Math.min(32, ((slot - 4) / ctx.measureText(shown).width) * 100);
    const row = 24;
    const base = h - row * (next.length - 1) - 12;

    ctx.font = serif(px);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = t.text;
    const x0 = slot - ctx.measureText(shown).width - 2;
    ctx.fillText(shown, x0, base);
    const mid = (i) => x0 + (ctx.measureText(shown.slice(0, i)).width + ctx.measureText(shown.slice(0, i + 1)).width) / 2;

    const last = shown.length - 1;
    const y = base - px * 0.82;
    ctx.strokeStyle = t.linkBlue;
    for (let i = 0; i < last; i++) {
        const p = attention[from + i];
        if (p < 0.01) continue;
        const a = mid(i);
        const b = mid(last);
        ctx.globalAlpha = Math.min(1, 0.3 + p * 2);
        ctx.lineWidth = 1 + p * 9;
        ctx.beginPath();
        ctx.ellipse((a + b) / 2, y, (b - a) / 2, Math.min(y - 6, 8 + (b - a) * 0.3), 0, Math.PI, Math.PI * 2);
        ctx.stroke();
    }
    ctx.globalAlpha = 1;

    const room = w - slot - 66;
    next.forEach(([ch, p], i) => {
        const cy = base + i * row;
        ctx.textAlign = 'left';
        ctx.font = serif(i === 0 ? px : Math.min(px, 21));
        ctx.fillStyle = i === 0 ? t.linkBlue : t.muted;
        ctx.fillText(ch, slot, cy);
        ctx.fillStyle = i === 0 ? t.linkBlue : t.faint;
        ctx.fillRect(slot + 22, cy - 11, Math.max(1, p * room), 11);
        ctx.font = sans(14);
        ctx.fillStyle = i === 0 ? t.textBright : t.muted;
        ctx.fillText(percent(p), slot + 28 + p * room, cy);
    });
}

// ---------- diffusion: a strip of steps, and the guess under each ----------
const frames = figures.diffusion.frames.map((f) => ({ step: f.step, noisy: unit(f.noisy), guess: unit(f.guess) }));

function drawDiffusion() {
    const c = fit($('fig-diffusion'));
    if (!c) return;
    const { ctx, w, h } = c;
    const t = tokens();
    const shown = w < 600 ? [0, 2, 4, 7].map((i) => frames[i]) : frames;
    const n = shown.length;
    const gap = w < 600 ? 8 : 12;
    const head = 24;
    const size = Math.floor(Math.min((w - 2 - gap * (n - 1)) / n, (h - head * 2 - 14) / 2));
    const stepX = (w - 2 - size) / (n - 1);
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'left';
    const y2 = head + size + 12 + head;
    shown.forEach((f, i) => {
        const x = Math.round(1 + i * stepX);
        ctx.font = sans(14);
        ctx.fillStyle = t.muted;
        ctx.fillText(i === 0 ? `Step ${f.step}` : String(f.step), x, head - 9);
        image(ctx, f.noisy, 28, 28, x, head, size);
        image(ctx, f.guess, 28, 28, x, y2, size);
    });
    ctx.fillStyle = t.muted;
    ctx.fillText('What the model thinks is underneath', 1, y2 - 9);
}

const drawings = [['fig-mlp', drawMlp], ['fig-cnn', drawCnn], ['fig-transformer', drawTransformer], ['fig-diffusion', drawDiffusion]];
for (const [id, draw] of drawings) keepDrawn($(id), draw);
onThemeChange(() => drawings.forEach(([, draw]) => draw()));
