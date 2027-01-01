import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const root = new URL('../public/', import.meta.url);
const read = (name) => fs.readFileSync(new URL(name, root), 'utf8');
const load = (name) => import(new URL(name, root));
const bytes = (name) => {
    const b = fs.readFileSync(new URL(name, root));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const pages = ['index.html', 'mlp.html', 'cnn.html', 'transformer.html', 'diffusion.html'];
const scripts = ['js/ui/', 'js/pages/'].flatMap((dir) => fs.readdirSync(new URL(dir, root)).map((f) => dir + f));

// Browsers may hold a script for hours, so a page must never mix two versions.
test('every page, ui module and stylesheet is asked for with the same version', () => {
    const found = new Set();
    for (const name of pages) {
        for (const [, url] of read(name).matchAll(/(?:src|href)="(\.\/(?:js\/(?:ui|pages|theme)|css\/)[^"]*)"/g)) {
            assert.match(url, /\?v=\d+$/, `${name}: ${url}`);
            found.add(url.split('?')[1]);
        }
    }
    for (const name of scripts) {
        for (const [, url] of read(name).matchAll(/(?:from |import )'(\.[^']*)'/g)) {
            if (url.includes('/engine/')) continue;
            assert.match(url, /\?v=\d+$/, `${name}: ${url}`);
            found.add(url.split('?')[1]);
        }
    }
    assert.equal(found.size, 1, [...found].join(' '));
});

test('every element a script looks up is on its page', () => {
    for (const page of ['mlp', 'cnn', 'transformer', 'diffusion']) {
        const html = read(`${page}.html`);
        for (const [, id] of read(`js/pages/${page}.js`).matchAll(/\$\('([\w-]+)'\)/g)) {
            assert.ok(html.includes(`id="${id}"`), `${page}: #${id}`);
        }
    }
});

test('the figures on the first page are what the shipped models answer', async () => {
    const { parseWeights } = await load('js/engine/weights.js');
    const { parseDataset } = await load('js/engine/mnist.js');
    const { MLP } = await load('js/engine/mlp.js');
    const { Transformer } = await load('js/engine/transformer.js');
    const figures = (await load('js/pages/home-figures.js')).default;
    const digits = parseDataset(bytes('data/mnist-test.bin'));

    const w = parseWeights(bytes('data/weights/mlp-ref.bin'));
    const net = new MLP(w.meta.sizes, { hidden: w.meta.hidden }).loadTensors(w.tensors);
    const { out } = net.forwardBatch(digits.image(figures.mlp.test), 1);
    assert.equal(digits.labels[figures.mlp.test], figures.mlp.label);
    figures.mlp.out.forEach((p, d) => assert.ok(Math.abs(p - out[d]) < 0.001, `digit ${d}`));

    assert.equal(digits.labels[figures.cnn.test], figures.cnn.label);
    assert.ok(read('js/pages/mlp.js').includes(`EXAMPLE = ${figures.mlp.test};`));
    assert.ok(read('js/pages/cnn.js').includes(`EXAMPLE = ${figures.cnn.test};`));

    const t = parseWeights(bytes('data/weights/transformer-ref.bin'));
    const model = new Transformer(t);
    const { logits } = model.forward(Array.from(figures.transformer.text, (ch) => t.meta.chars.indexOf(ch)));
    const last = Array.from(logits.slice(-t.meta.vocab));
    const total = last.reduce((sum, v) => sum + Math.exp(v), 0);
    for (const [ch, p] of figures.transformer.next) {
        assert.ok(Math.abs(Math.exp(last[t.meta.chars.indexOf(ch)]) / total - p) < 0.001, ch);
    }
});

test('axis ticks are round numbers inside the range', async () => {
    const { ticks } = await load('js/ui/plot.js');
    assert.deepEqual(ticks(0, 1, 4), [0, 0.25, 0.5, 0.75, 1]);
    assert.deepEqual(ticks(-1.3, 1.2, 4), [-1, 0, 1]);
    assert.deepEqual(ticks(5, 5), [5]);
});

test('a dataset image reaches the network untouched, a drawing is centered first', async () => {
    const { DrawBox } = await load('js/ui/drawbox.js');
    const { parseDataset, preprocessDrawing } = await load('js/engine/mnist.js');
    const input = Object.getOwnPropertyDescriptor(DrawBox.prototype, 'input').get;
    const digits = parseDataset(bytes('data/mnist-test.bin'));
    let moved = 0;
    for (let i = 0; i < 50; i++) {
        const value = Float32Array.from(digits.image(i));
        assert.deepEqual(input.call({ source: 'dataset', value }), value);
        const drawn = input.call({ source: 'drawn', value });
        assert.deepEqual(drawn, preprocessDrawing(value));
        if (drawn.some((v, k) => Math.abs(v - value[k]) > 1e-6)) moved++;
    }
    assert.ok(moved > 0);
});

test('an import adds to the digits that are there and never takes one away', async () => {
    const { addExamples, cleanExamples, MAX_EXAMPLES } = await load('js/ui/userdigits.js');
    const digit = (label, v) => ({ label, px: new Array(784).fill(v) });
    const mine = [digit(1, 1), digit(2, 2), digit(3, 3)];
    const got = addExamples(mine, [digit(3, 3), digit(4, 4), { label: 11, px: [] }, null]);
    assert.deepEqual(got.examples.map((e) => e.label), [1, 2, 3, 4]);
    assert.deepEqual([got.added, got.same, got.skipped], [1, 1, 2]);
    assert.equal(mine.length, 3);
    assert.deepEqual(addExamples(mine, []).examples, mine);
    // what doesn't fit is counted, not squeezed in
    const full = Array.from({ length: MAX_EXAMPLES }, (_, i) => digit(i % 10, i / 2));
    assert.deepEqual([addExamples(full, [digit(5, 255)]).added, addExamples(full, [digit(5, 255)]).skipped], [0, 1]);
    assert.equal(cleanExamples([...full, digit(1, 1)]).length, MAX_EXAMPLES);
});
