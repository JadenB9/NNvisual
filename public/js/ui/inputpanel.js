import { DrawBox } from './drawbox.js?v=10';
import { drawHeat } from './heat.js?v=10';
import { pixelAxes } from './plot.js?v=10';
import { mulberry32 } from '../engine/rng.js';

import { makeClickable } from './controls.js?v=10';

// One random test digit of each class, 0 to 9, as buttons. onPick receives the
// Float32Array(784); label(d) names the button.
export function fillDigits(strip, testSet, { seed = Date.now() & 0xffff, label, onPick }) {
    strip.textContent = '';
    const rand = mulberry32(seed);
    for (let d = 0; d < 10; d++) {
        let idx = -1;
        for (let tries = 0; tries < 200; tries++) {
            const i = Math.floor(rand() * testSet.count);
            if (testSet.labels[i] === d) { idx = i; break; }
        }
        if (idx < 0) continue;
        const c = document.createElement('canvas');
        c.width = 28;
        c.height = 28;
        c.className = 'pix';
        const img = testSet.image(idx);
        drawHeat(c, img, 28, 28, { max: 1 });
        makeClickable(c, label(d), () => onPick(img));
        strip.append(c);
    }
}

// The input column shared by the CNN and diffusion pages: draw box with clear
// and undo, real digits to load, and a preview of what the network gets.
// onInput receives that as a Float32Array(784).
export function initInputPanel({ drawId, clearId, undoId, samplesId, shuffleId, previewId, testSet, onInput }) {
    const previewEl = previewId ? document.getElementById(previewId) : null;
    let current = new Float32Array(784);

    const canvas = document.getElementById(drawId);
    const box = new DrawBox(canvas, {
        onchange() {
            current = box.input;
            if (previewEl) drawHeat(previewEl, current, 28, 28, { max: 1 });
            onInput(current, box);
        },
    });
    pixelAxes(canvas, 28, 7);

    document.getElementById(clearId).addEventListener('click', () => box.clear());
    document.getElementById(undoId).addEventListener('click', () => box.undo());

    const fillSamples = () => fillDigits(document.getElementById(samplesId), testSet, {
        label: (d) => `Load a test digit: ${d}`,
        onPick: (img) => box.setValue(img),
    });
    document.getElementById(shuffleId).addEventListener('click', fillSamples);
    fillSamples();

    return {
        box,
        get value() { return current; },
    };
}
