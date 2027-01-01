// Line chart over epochs for the loss and accuracy histories. Series colors
// are token names (see ui/theme.js) so the chart follows the theme.
import { tokens } from './theme.js?v=10';
import { fit, axes, keepDrawn, mono, ticks } from './plot.js?v=10';

export class LineChart {
    constructor(canvas, series, { yMax = null, emptyMax = 1, format = (v) => v.toFixed(2) } = {}) {
        this.canvas = canvas;
        this.series = series.map((s) => ({ ...s, data: [] }));
        this.yMax = yMax;
        this.emptyMax = emptyMax;   // top of the axis before there is data
        this.format = format;
        keepDrawn(canvas, () => this.draw());
    }

    push(...values) {
        values.forEach((v, i) => {
            if (v != null && this.series[i]) this.series[i].data.push(v);
        });
        this.draw();
    }

    // clears the live run; a pinned run stays so the next run can be compared to it
    reset() {
        this.series[0].data = [];
        this.draw();
    }

    // a second series drawn in the quiet color, so two runs can be compared
    pin(label) {
        const live = this.series[0];
        if (!live.data.length) return false;
        this.series[1] = { color: 'faint', label, data: live.data.slice() };
        this.draw();
        return true;
    }

    unpin() {
        this.series.length = 1;
        this.draw();
    }

    draw() {
        const c = fit(this.canvas);
        if (!c) return;
        const t = tokens();
        const { ctx } = c;
        const n = Math.max(...this.series.map((s) => s.data.length));
        let max = this.yMax;
        if (max == null) {
            max = Math.max(0, ...this.series.flatMap((s) => s.data)) || this.emptyMax;
            const step = ticks(0, max, 4);
            max = Math.max(max, step[step.length - 1]) * 1.04;
        }
        // epoch 1 sits on the left edge; a short run keeps some room to grow
        const last = Math.max(5, n);
        const xTicks = [1, ...ticks(0, last, 6).filter((e) => e > 1 && Number.isInteger(e))];
        const { xAt, yAt, left, right, top, bottom } = axes(c, {
            x: { min: 1, max: last, ticks: xTicks, label: 'epoch' },
            y: { min: 0, max, format: this.yMax === 1 ? (v) => `${Math.round(v * 100)}%` : undefined },
        });
        ctx.textBaseline = 'middle';
        if (n < 1) {
            ctx.fillStyle = t.muted;
            ctx.textAlign = 'center';
            ctx.font = mono(12);
            ctx.fillText('Press Train to start the curve', (left + right) / 2, top + (bottom - top) * 0.38);
            return;
        }

        ctx.save();
        ctx.beginPath();
        ctx.rect(left, top - 6, right - left + 6, bottom - top + 6);
        ctx.clip();
        // the pinned run goes underneath the live one
        for (const s of [...this.series].reverse()) {
            if (!s.data.length) continue;
            ctx.strokeStyle = ctx.fillStyle = t[s.color];
            ctx.lineWidth = 2;
            ctx.setLineDash(s === this.series[0] ? [] : [6, 4]);
            ctx.beginPath();
            const step = Math.max(1, Math.floor(s.data.length / 400));
            for (let i = 0; i < s.data.length; i += step) ctx.lineTo(xAt(i + 1), yAt(s.data[i]));
            ctx.lineTo(xAt(s.data.length), yAt(s.data[s.data.length - 1]));
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.arc(xAt(s.data.length), yAt(s.data[s.data.length - 1]), 3.5, 0, Math.PI * 2);
            ctx.fill();
        }
        ctx.restore();

        // key with the latest values, in the corner these curves stay out of
        const rows = this.series.filter((s) => s.data.length);
        rows.forEach((s, i) => {
            const y = this.yMax === 1 ? bottom - 14 - (rows.length - 1 - i) * 20 : top + 15 + i * 20;
            const text = `${s.label} ${this.format(s.data[s.data.length - 1])}`;
            ctx.font = mono(12, 700);
            ctx.textAlign = 'right';
            ctx.fillStyle = t[s.color];
            ctx.fillText(text, right - 10, y + 1);
            const x = right - 18 - ctx.measureText(text).width;
            ctx.strokeStyle = t[s.color];
            ctx.lineWidth = 2;
            ctx.setLineDash(s === this.series[0] ? [] : [6, 4]);
            ctx.beginPath();
            ctx.moveTo(x - 24, y);
            ctx.lineTo(x, y);
            ctx.stroke();
            ctx.setLineDash([]);
        });
    }
}
