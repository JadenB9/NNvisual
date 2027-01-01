import { drawHeat } from '../ui/heat.js?v=10';
import { tokens, withAlpha } from '../ui/theme.js?v=10';
import { keepDrawn, mono } from '../ui/plot.js?v=10';

// Renders the whole forward pass: input grid -> unrolled 784 strip -> layer
// columns -> output digits. Everything drawn is read straight off the last
// real forward pass (acts) or the last real backward pass (grads). Colors are
// the theme tokens: ok/err for weight sign, ink for activation.

export class Pipeline {
    constructor(canvas, inspector, inspHeat, inspText) {
        this.canvas = canvas;
        this.inspector = inspector;
        this.inspHeat = inspHeat;
        this.inspText = inspText;
        this.net = null;
        this.acts = null;
        this.input = null;
        this.pulse = 0;       // forward sweep progress 0..1 (1 = idle)
        this.bpPulse = 1;     // backward sweep progress
        this.hover = null;
        this.byKey = false;   // hover was set with the arrow keys
        this.geom = null;
        keepDrawn(canvas, () => this.draw());

        canvas.addEventListener('pointermove', (e) => this.onMove(e));
        // a finger has no hover: a tap pins the inspector on a neuron, and a
        // tap on empty space (or the next tap) moves or closes it
        canvas.addEventListener('pointerdown', (e) => {
            if (e.pointerType !== 'mouse') this.onMove(e);
        });
        canvas.addEventListener('pointerleave', (e) => {
            if (e.pointerType === 'mouse') this.close();
        });
        canvas.addEventListener('keydown', (e) => this.onKey(e));
        // what a finger pinned stays when the next tap is on a button
        canvas.addEventListener('blur', () => { if (this.byKey) this.close(); });
    }

    close() {
        this.hover = null;
        this.inspector.classList.remove('show');
        this.draw();
    }

    setState(net, acts, input) {
        if (net !== this.net && this.hover) this.close();     // its numbers are gone
        this.net = net;
        this.acts = acts;
        this.input = input;
    }

    startPulse() { this.pulse = 0; }
    startBackprop() { if (this.net && this.net.lastGrads) this.bpPulse = 0; }

    // node positions for the current net + canvas size
    layout() {
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const w = this.canvas.clientWidth;
        const h = this.canvas.clientHeight;
        if (this.canvas.width !== Math.round(w * dpr)) this.canvas.width = Math.round(w * dpr);
        if (this.canvas.height !== Math.round(h * dpr)) this.canvas.height = Math.round(h * dpr);

        const sizes = this.net.sizes;
        // on a phone-width canvas the 28x28 grid would squeeze the layers
        // together, and the input panel already shows it, so drop it
        const compact = w < 520;
        const gridSize = compact ? 0 : Math.min(120, h * 0.3);
        const gridX = 1;
        const stripX = compact ? 18 : gridX + gridSize + 46;
        const outX = w - 34;
        const layerCount = sizes.length - 1; // hidden layers + output columns
        const span = outX - (stripX + 60);
        const xs = [stripX];
        for (let l = 1; l < sizes.length; l++) {
            xs.push(stripX + 60 + ((l - 1) / Math.max(1, layerCount - 1)) * span);
        }
        const nodeY = (count, idx) => {
            const usable = h - 70;
            const spacing = Math.min(usable / Math.max(count - 1, 1), 34);
            return h / 2 + (idx - (count - 1) / 2) * spacing;
        };
        // circles shrink when a layer is crowded so they never overlap
        const nodeR = (count) => {
            const usable = h - 70;
            const spacing = Math.min(usable / Math.max(count - 1, 1), 34);
            return Math.max(3, Math.min(9, spacing * 0.4));
        };
        this.geom = { w, h, dpr, compact, gridX, gridSize, stripX, xs, nodeY, nodeR, stripTop: 34, stripH: h - 68 };
        return this.geom;
    }

    // the nearest neuron; a finger may miss it by more than a mouse
    nodeAt(px, py, reach = 10) {
        if (!this.geom || !this.net) return null;
        let best = null;
        let bestD = Infinity;
        const { xs, nodeY, nodeR } = this.geom;
        for (let l = 1; l < this.net.sizes.length; l++) {
            const count = this.net.sizes[l];
            const hit = Math.max(reach, nodeR(count) + 4);
            for (let i = 0; i < count; i++) {
                const dx = px - xs[l];
                const dy = py - nodeY(count, i);
                const d = dx * dx + dy * dy;
                if (d < hit * hit && d < bestD) { bestD = d; best = { layer: l, index: i }; }
            }
        }
        return best;
    }

    onMove(e) {
        if (!this.net) return;
        const r = this.canvas.getBoundingClientRect();
        const hit = this.nodeAt(e.clientX - r.left, e.clientY - r.top, e.pointerType === 'mouse' ? 10 : 24);
        const changed = hit?.layer !== this.hover?.layer || hit?.index !== this.hover?.index;
        this.hover = hit;
        this.byKey = false;
        if (hit) {
            this.showInspector(hit, e.clientX - r.left, e.clientY - r.top);
        } else {
            this.inspector.classList.remove('show');
        }
        if (changed) this.draw();
    }

    // the arrow keys walk from neuron to neuron
    onKey(e) {
        if (e.key === 'Escape') { this.close(); return; }
        const move = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] }[e.key];
        if (!move || !this.net || !this.geom) return;
        e.preventDefault();
        const { sizes } = this.net;
        const at = this.hover || { layer: 1, index: 0 };
        const layer = this.hover ? Math.max(1, Math.min(sizes.length - 1, at.layer + move[0])) : 1;
        const count = sizes[layer];
        // another layer is entered at the same height
        const index = layer !== at.layer ? Math.round((at.index / Math.max(1, sizes[at.layer] - 1)) * (count - 1))
            : this.hover ? Math.max(0, Math.min(count - 1, at.index + move[1])) : 0;
        this.hover = { layer, index };
        this.byKey = true;
        this.showInspector(this.hover, this.geom.xs[layer], this.geom.nodeY(count, index));
        this.draw();
    }

    showInspector(hit, px, py) {
        const net = this.net;
        const l = hit.layer - 1; // weight matrix index feeding this node
        const idx = hit.index;
        const nIn = net.sizes[l];
        const w = net.weights[l].subarray(idx * nIn, (idx + 1) * nIn);
        const z = this.acts ? this.acts.zs?.[l]?.[idx] : null;
        const a = this.acts ? this.acts.acts[hit.layer][idx] : null;

        // weights from the pixels make a picture, the others a strip
        const picture = nIn === 784;
        this.inspHeat.style.height = picture ? '112px' : '22px';
        this.inspHeat.style.width = picture ? '112px' : '100%';
        drawHeat(this.inspHeat, w, picture ? 28 : nIn, picture ? 28 : 1, { signed: true });

        const output = hit.layer === net.sizes.length - 1;
        const name = document.createElement('b');
        name.textContent = output ? `Output ${idx}` : `Hidden layer ${hit.layer}, neuron ${idx + 1}`;
        const list = document.createElement('dl');
        const row = (label, v) => {
            const dt = document.createElement('dt');
            const dd = document.createElement('dd');
            dt.textContent = label;
            dd.textContent = v.toFixed(3).replace('-', '−');
            list.append(dt, dd);
        };
        row('Bias', net.biases[l][idx]);
        if (z != null) row(output ? 'Score' : 'Weighted sum', z);
        if (a != null && !output) row('Activation', a);
        const note = document.createElement('p');
        note.textContent = picture
            ? 'Its 784 weights as an image: the pattern it looks for.'
            : `Its ${nIn} incoming weights, green positive and red negative.`;
        this.inspText.replaceChildren(name, list, note);
        this.inspector.classList.add('show');

        const wrap = this.canvas.parentElement.getBoundingClientRect();
        const bx = Math.max(0, Math.min(px + 18, wrap.width - this.inspector.offsetWidth));
        const by = Math.max(0, Math.min(py + 12, wrap.height - this.inspector.offsetHeight));
        this.inspector.style.left = `${bx}px`;
        this.inspector.style.top = `${by}px`;
    }

    draw() {
        if (!this.net || !this.canvas.clientWidth) return;
        const g = this.layout();
        const ctx = this.canvas.getContext('2d');
        ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
        ctx.clearRect(0, 0, g.w, g.h);
        const t = tokens();

        const net = this.net;
        const acts = this.acts;
        const sizes = net.sizes;
        const grads = net.lastGrads;
        const bpActive = this.bpPulse < 1;

        // ---- input grid + unrolled strip ----
        if (this.input) {
            if (!g.compact) this.drawInputGrid(ctx, g);
            this.drawStrip(ctx, g);
        }

        // ---- edges ----
        // strip -> first layer: strongest contributions per neuron. When the
        // canvas is empty (or a layer is relu-dead) fall back to weight
        // magnitude so every connection in the architecture stays visible.
        const inActs = acts ? acts.acts[0] : null;
        const firstW = net.weights[0];
        const n1 = sizes[1];
        const r1 = g.nodeR(n1);
        for (let j = 0; j < n1; j++) {
            const picks = topContrib(firstW, inActs, j, 784, 5);
            for (const p of picks) {
                const sy = g.stripTop + (p.i / 783) * g.stripH;
                this.edge(ctx, g.stripX + 8, sy, g.xs[1] - r1 - 1, g.nodeY(n1, j), p.w, p.m, 1, bpActive, grads, 0, j, p.i);
            }
        }
        // later layers: every edge, always
        for (let l = 1; l < sizes.length - 1; l++) {
            const wArr = net.weights[l];
            const from = sizes[l];
            const to = sizes[l + 1];
            const rf = g.nodeR(from);
            const rt = g.nodeR(to);
            const src = acts ? acts.acts[l] : null;
            let srcPeak = 0;
            if (src) for (let i = 0; i < from; i++) srcPeak = Math.max(srcPeak, Math.abs(src[i]));
            const useActs = srcPeak > 1e-6;
            const signal = (j, i) => {
                const wv = Math.abs(wArr[j * from + i]);
                return useActs ? wv * (Math.abs(src[i]) / srcPeak) : wv;
            };
            let max = 1e-9;
            for (let j = 0; j < to; j++) {
                for (let i = 0; i < from; i++) max = Math.max(max, signal(j, i));
            }
            for (let j = 0; j < to; j++) {
                for (let i = 0; i < from; i++) {
                    const wv = wArr[j * from + i];
                    const m = signal(j, i) / max;
                    this.edge(ctx, g.xs[l] + rf + 1, g.nodeY(from, i), g.xs[l + 1] - rt - 1, g.nodeY(to, j), wv, m, l + 1, bpActive, grads, l, j, i);
                }
            }
        }

        // forward pulse band
        if (this.pulse < 1) {
            const x = g.stripX + this.pulse * (g.xs[sizes.length - 1] - g.stripX);
            const grad = ctx.createLinearGradient(x - 30, 0, x + 30, 0);
            grad.addColorStop(0, withAlpha(t.ink, 0));
            grad.addColorStop(0.5, withAlpha(t.ink, 0.10));
            grad.addColorStop(1, withAlpha(t.ink, 0));
            ctx.fillStyle = grad;
            ctx.fillRect(x - 30, 20, 60, g.h - 40);
        }

        // ---- nodes ----
        ctx.font = mono(12);
        for (let l = 1; l < sizes.length; l++) {
            const count = sizes[l];
            const radius = g.nodeR(count);
            // the outputs fill by probability: a large negative score is a "no"
            const vals = !acts ? null : l === sizes.length - 1 ? acts.out : acts.acts[l];
            let peak = 1e-9;
            if (vals) for (let i = 0; i < count; i++) peak = Math.max(peak, Math.abs(vals[i]));
            for (let i = 0; i < count; i++) {
                const x = g.xs[l];
                const y = g.nodeY(count, i);
                const v = vals ? Math.abs(vals[i]) / peak : 0;
                ctx.beginPath();
                ctx.arc(x, y, radius, 0, Math.PI * 2);
                // paper first, so the lines behind don't read as activation
                ctx.fillStyle = t.page;
                ctx.fill();
                ctx.fillStyle = withAlpha(t.ink, v);
                ctx.fill();
                const pointed = this.hover && this.hover.layer === l && this.hover.index === i;
                ctx.strokeStyle = pointed ? t.mark : t.muted;
                ctx.lineWidth = pointed ? 3 : 1;
                ctx.stroke();
                if (l === sizes.length - 1) {
                    ctx.fillStyle = t.text;
                    ctx.textAlign = 'left';
                    ctx.textBaseline = 'middle';
                    ctx.fillText(String(i), x + radius + 7, y + 1);
                }
            }
        }

        // column captions
        ctx.fillStyle = t.muted;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'alphabetic';
        // short captions when the columns sit too close for the long ones
        const gap = g.xs[2] - g.xs[1] || Infinity;
        const short = gap < 90;
        if (!g.compact) {
            ctx.textAlign = 'left';
            ctx.fillText('28 × 28 pixels', g.gridX, g.h / 2 - g.gridSize / 2 - 10);
            ctx.textAlign = 'center';
        }
        // under the strip, so it never collides with the first hidden caption
        ctx.fillText('784', g.stripX, g.stripTop + g.stripH + 20);
        for (let l = 1; l < sizes.length - 1; l++) {
            ctx.fillText(short ? `H${l}` : `Hidden ${l}`, g.xs[l], 18);
        }
        ctx.textAlign = 'right';
        ctx.fillText('Output', g.w, 18);
    }

    edge(ctx, x0, y0, x1, y1, w, m, stage, bpActive, grads, gl, gj, gi) {
        // during backprop replay recolor by the real gradient, sweeping
        // right-to-left; -grad is the direction the weight will move
        if (bpActive && grads) {
            const stages = this.net.sizes.length - 1;
            const stageStart = (stages - stage) / stages;
            const local = (this.bpPulse - stageStart) * stages;
            if (local <= 0) { this.plainEdge(ctx, x0, y0, x1, y1, w, m * 0.35); return; }
            const gv = grads.gw[gl][gj * this.net.sizes[gl] + gi];
            let gm = Math.abs(gv) / (this.gradPeak(gl) || 1e-9);
            gm = Math.min(1, gm);
            if (gm < 0.03) { this.plainEdge(ctx, x0, y0, x1, y1, w, m * 0.3); return; }
            ctx.strokeStyle = gv <= 0 ? tokens().ok : tokens().err; // weight moves opposite the gradient
            ctx.globalAlpha = 0.15 + 0.8 * gm * Math.min(1, local);
            ctx.lineWidth = 0.6 + 2.6 * gm;
            ctx.beginPath();
            ctx.moveTo(x0, y0);
            ctx.lineTo(x1, y1);
            ctx.stroke();
            ctx.globalAlpha = 1;
            return;
        }
        this.plainEdge(ctx, x0, y0, x1, y1, w, m);
    }

    plainEdge(ctx, x0, y0, x1, y1, w, m) {
        const t = tokens();
        ctx.strokeStyle = w >= 0 ? t.ok : t.err;
        ctx.globalAlpha = 0.08 + 0.8 * Math.min(1, m);
        ctx.lineWidth = 0.5 + 2.2 * Math.min(1, m);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.globalAlpha = 1;
    }

    gradPeak(l) {
        if (this._gradPeakCache && this._gradPeakCache.grads === this.net.lastGrads) {
            return this._gradPeakCache.peaks[l];
        }
        const peaks = this.net.lastGrads.gw.map((gw) => {
            let p = 0;
            for (let i = 0; i < gw.length; i++) p = Math.max(p, Math.abs(gw[i]));
            return p;
        });
        this._gradPeakCache = { grads: this.net.lastGrads, peaks };
        return peaks[l];
    }

    drawInputGrid(ctx, g) {
        const t = tokens();
        const cell = g.gridSize / 28;
        const top = g.h / 2 - g.gridSize / 2;
        ctx.fillStyle = t.bg;
        ctx.fillRect(g.gridX, top, g.gridSize, g.gridSize);
        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                const v = this.input[y * 28 + x];
                if (v < 0.02) continue;
                ctx.fillStyle = withAlpha(t.ink, v);
                ctx.fillRect(g.gridX + x * cell, top + y * cell, cell + 0.5, cell + 0.5);
            }
        }
        ctx.strokeStyle = t.borderStrong;
        ctx.lineWidth = 1;
        ctx.strokeRect(g.gridX, top, g.gridSize, g.gridSize);

        // unroll guides: corners of the grid flow to the strip's ends
        ctx.strokeStyle = withAlpha(t.faint, 0.5);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(g.gridX + g.gridSize, top);
        ctx.lineTo(g.stripX - 3, g.stripTop);
        ctx.moveTo(g.gridX + g.gridSize, top + g.gridSize);
        ctx.lineTo(g.stripX - 3, g.stripTop + g.stripH);
        ctx.stroke();
    }

    drawStrip(ctx, g) {
        const t = tokens();
        const n = 784;
        for (let i = 0; i < n; i++) {
            const v = this.input[i];
            if (v < 0.02) continue;
            const y = g.stripTop + (i / (n - 1)) * g.stripH;
            ctx.fillStyle = withAlpha(t.ink, 0.25 + v * 0.75);
            ctx.fillRect(g.stripX - 3, y - 0.6, 7, 1.4);
        }
        ctx.strokeStyle = t.borderStrong;
        ctx.lineWidth = 1;
        ctx.strokeRect(g.stripX - 4.5, g.stripTop - 2, 10, g.stripH + 4);
    }

    tick() {
        let moving = false;
        if (this.pulse < 1) { this.pulse = Math.min(1, this.pulse + 0.06); moving = true; }
        if (this.bpPulse < 1) { this.bpPulse = Math.min(1, this.bpPulse + 0.02); moving = true; }
        return moving;
    }
}

function topContrib(w, x, j, nIn, k) {
    // active pixels weight the pick; a blank canvas falls back to |w| so the
    // wiring never disappears
    let hasInk = false;
    if (x) {
        for (let i = 0; i < nIn; i++) {
            if (x[i] >= 0.05) { hasInk = true; break; }
        }
    }
    const picks = [];
    for (let i = 0; i < nIn; i++) {
        const wv = w[j * nIn + i];
        const m = hasInk ? (x[i] >= 0.05 ? Math.abs(wv * x[i]) : 0) : Math.abs(wv);
        if (m === 0) continue;
        if (picks.length < k) {
            picks.push({ i, w: wv, m });
            picks.sort((a, b) => a.m - b.m);
        } else if (m > picks[0].m) {
            picks[0] = { i, w: wv, m };
            picks.sort((a, b) => a.m - b.m);
        }
    }
    const peak = picks.length ? picks[picks.length - 1].m : 1;
    return picks.map((p) => ({ ...p, m: (p.m / (peak || 1)) * (hasInk ? 1 : 0.4) }));
}
