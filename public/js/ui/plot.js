// What the plots share: sharp canvases that follow their CSS size, the two
// fonts, axes with round-number ticks, and pixel numbers around an image.
import { tokens } from './theme.js?v=3';

const SANS = '"Atkinson", "Segoe UI", system-ui, sans-serif';
const SERIF = '"STIX Two", "STIX Two Text", Cambria, Georgia, serif';

export const sans = (px, weight = 400) => `${weight} ${px}px ${SANS}`;
export const serif = (px, style = 'normal') => `${style} ${px}px ${SERIF}`;

// Match the bitmap to the element and the screen, and draw in CSS pixels.
// Null while the canvas isn't laid out (inside a hidden tab, for one).
export function fit(canvas) {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (!w || !h) return null;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    const bw = Math.round(w * dpr);
    const bh = Math.round(h * dpr);
    if (canvas.width !== bw) canvas.width = bw;
    if (canvas.height !== bh) canvas.height = bh;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
}

// Redraw when the canvas changes size or shows for the first time, and once
// the fonts are in: canvas text drawn before that keeps the fallback face.
export function keepDrawn(canvas, draw) {
    new ResizeObserver(() => draw()).observe(canvas);
    if (document.fonts) {
        Promise.all([sans(14), sans(14, 600), serif(14), serif(14, 'italic')].map((f) => document.fonts.load(f)))
            .then(() => draw(), () => {});
    }
}

// round numbers covering lo..hi, about `count` of them
export function ticks(lo, hi, count = 4) {
    const span = hi - lo;
    if (!(span > 0)) return [lo];
    const rough = span / count;
    const mag = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= rough * 0.999);
    const out = [];
    for (let i = Math.ceil(lo / step - 1e-9); i * step <= hi + step * 1e-9; i++) out.push(Number((i * step).toPrecision(12)));
    return out;
}

const plain = (v) => String(v).replace('-', '−');

// A framed plot. x and y are { min, max, label, ticks?, format? }; returns the
// two scales and the frame to draw in.
export function axes({ ctx, w, h }, { x, y }) {
    const t = tokens();
    const left = 42;
    const right = w - 14;
    const top = y.label ? 24 : 10;
    const bottom = h - 38;
    const xAt = (v) => left + ((v - x.min) / (x.max - x.min)) * (right - left);
    const yAt = (v) => bottom - ((v - y.min) / (y.max - y.min)) * (bottom - top);

    ctx.font = sans(13);
    ctx.lineWidth = 1;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const v of y.ticks || ticks(y.min, y.max, 4)) {
        const py = Math.round(yAt(v)) + 0.5;
        ctx.strokeStyle = t.border;
        ctx.beginPath();
        ctx.moveTo(left, py);
        ctx.lineTo(right, py);
        ctx.stroke();
        ctx.fillStyle = t.muted;
        ctx.fillText((y.format || plain)(v), left - 8, py);
    }
    ctx.textBaseline = 'top';
    ctx.textAlign = 'center';
    ctx.strokeStyle = t.borderStrong;
    for (const v of x.ticks || ticks(x.min, x.max, 5)) {
        const px = Math.round(xAt(v)) + 0.5;
        ctx.beginPath();
        ctx.moveTo(px, bottom);
        ctx.lineTo(px, bottom + 5);
        ctx.stroke();
        ctx.fillText((x.format || plain)(v), px, bottom + 8);
    }
    ctx.strokeRect(left + 0.5, top + 0.5, right - left - 1, bottom - top);
    if (y.label) {
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(y.label, left, top - 9);
    }
    if (x.label) {
        ctx.textAlign = 'right';
        ctx.textBaseline = 'alphabetic';
        ctx.fillText(x.label, right, h - 3);
    }
    return { xAt, yAt, left, right, top, bottom };
}

// Pixel numbers along the left and bottom of a square image canvas.
export function pixelAxes(canvas, size, step) {
    const box = document.createElement('div');
    box.className = 'axes';
    canvas.replaceWith(box);
    box.append(canvas);
    for (const side of ['x', 'y']) {
        const rule = document.createElement('div');
        rule.className = `ax-${side}`;
        rule.setAttribute('aria-hidden', 'true');
        for (let v = 0; v <= size; v += step) {
            const s = document.createElement('span');
            s.textContent = String(v);
            s.style[side === 'x' ? 'left' : 'top'] = `${(v / size) * 100}%`;
            rule.append(s);
        }
        box.append(rule);
    }
}
