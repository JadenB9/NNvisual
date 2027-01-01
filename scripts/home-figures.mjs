// Computes the four drawings on the home page with the shipped weights, so the
// page doesn't have to download three megabytes of models to show them.
// Run it again whenever the weights change:
//   node scripts/home-figures.mjs [public folder]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const pub = path.resolve(process.argv[2] || path.join(path.dirname(fileURLToPath(import.meta.url)), '../public'));
const engine = (name) => import(pathToFileURL(path.join(pub, 'js/engine', name)));
const { parseWeights } = await engine('weights.js');
const { parseDataset } = await engine('mnist.js');
const { MLP } = await engine('mlp.js');
const { ConvNet } = await engine('conv.js');
const { Transformer } = await engine('transformer.js');
const { createSampler, makeSchedule, tEmbed } = await engine('diffusion.js');

const read = (name) => {
    const b = fs.readFileSync(path.join(pub, 'data', name));
    return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const bytes = (values, max = 1) => Buffer.from(Uint8Array.from(values, (v) => Math.round(Math.min(1, Math.max(0, v / max)) * 255))).toString('base64');
const signed = (values, max) => Buffer.from(Int8Array.from(values, (v) => Math.round((v / max) * 127)).buffer).toString('base64');
const peakOf = (values) => values.reduce((m, v) => Math.max(m, Math.abs(v)), 1e-9);
const round = (v, n = 3) => Number(v.toFixed(n));

const test = parseDataset(read('mnist-test.bin'));

// ---------- the perceptron on one test digit ----------
const MLP_DIGIT = 35;
const STRONGEST = 5;    // connections drawn per neuron of the first layer
function mlpFigure() {
    const w = parseWeights(read('weights/mlp-ref.bin'));
    const net = new MLP(w.meta.sizes, { hidden: w.meta.hidden }).loadTensors(w.tensors);
    const x = test.image(MLP_DIGIT);
    const { acts, out } = net.forwardBatch(x, 1);
    const [nIn, n1] = w.meta.sizes;
    const first = [];
    for (let j = 0; j < n1; j++) {
        const pulls = [];
        for (let i = 0; i < nIn; i++) if (x[i] >= 0.05) pulls.push([i, net.weights[0][j * nIn + i] * x[i]]);
        pulls.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
        const top = Math.abs(pulls[0][1]);
        first.push(pulls.slice(0, STRONGEST).map(([i, v]) => [i, round(v / top, 2)]));
    }
    const signals = (l) => {
        const from = w.meta.sizes[l];
        const v = Array.from(net.weights[l], (wv, k) => wv * acts[l][k % from]);
        return signed(v, peakOf(v));
    };
    return {
        test: MLP_DIGIT,
        label: test.labels[MLP_DIGIT],
        sizes: w.meta.sizes,
        accuracy: w.meta.testAcc,
        input: bytes(x),
        hidden: [bytes(acts[1], peakOf(acts[1])), bytes(acts[2], peakOf(acts[2]))],
        first,
        signals: [signals(1), signals(2)],
        out: Array.from(out, (v) => round(v)),
    };
}

// ---------- the convnet's first layer on another ----------
const CNN_DIGIT = 24;
function cnnFigure() {
    const w = parseWeights(read('weights/cnn-ref.bin'));
    const net = new ConvNet().loadTensors(w.tensors);
    const x = test.image(CNN_DIGIT);
    const s = net.forward(x);
    return {
        test: CNN_DIGIT,
        label: test.labels[CNN_DIGIT],
        accuracy: w.meta.testAcc,
        input: bytes(x),
        kernels: Array.from(net.c1w, (v) => round(v)),
        maps: bytes(s.relu1, peakOf(s.relu1)),
        guess: s.probs.indexOf(Math.max(...s.probs)),
    };
}

// ---------- one attention row and the character it leads to ----------
const LINE = 'Good night, good night! parting is such sweet sorr';
const LAYER = 1;
const HEAD = 0;
function transformerFigure() {
    const m = new Transformer(parseWeights(read('weights/transformer-ref.bin')));
    const { probs, fwd } = m.nextDistribution(m.encode(LINE), 1, 0);
    const T = fwd.T;
    const row = fwd.layers[LAYER].heads[HEAD].probs.slice((T - 1) * T, T * T);
    const order = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 5);
    return {
        text: LINE,
        layer: LAYER + 1,
        head: HEAD + 1,
        attention: Array.from(row, (v) => round(v)),
        next: order.map((i) => [m.chars[i], round(probs[i])]),
    };
}

// ---------- the run the diffusion page starts with ----------
const RUN = { classIdx: 3, seed: 7, steps: 30, guidance: 2 };
const FRAMES = [0, 5, 9, 13, 17, 21, 25, 29];
function diffusionFigure() {
    const w = parseWeights(read('weights/diffusion-ref.bin'));
    const { T, tDim, cDim, sizes, hidden } = w.meta;
    const net = new MLP(sizes, { task: 'regress', hidden }).loadTensors(w.tensors);
    const abar = makeSchedule(T);
    const predict = (xt, t, cls) => {
        const input = new Float32Array(sizes[0]);
        input.set(xt, 0);
        input.set(tEmbed(t, tDim), 784);
        input.set(w.tensors.ce.data.subarray(cls * cDim, (cls + 1) * cDim), 784 + tDim);
        const x0 = net.predict(input);
        return Float32Array.from(xt, (v, i) => (v - Math.sqrt(abar[t]) * Math.min(1, Math.max(-1, x0[i]))) / Math.sqrt(1 - abar[t]));
    };
    const sampler = createSampler(predict, { T, ...RUN });
    while (!sampler.done) sampler.step();
    const image = (a) => bytes(Array.from(a, (v) => (v + 1) / 2));
    return {
        digit: RUN.classIdx,
        seed: RUN.seed,
        steps: RUN.steps,
        guidance: RUN.guidance,
        frames: FRAMES.map((i) => ({
            step: i + 1,
            noisy: image(sampler.history[i].xt),
            guess: image(sampler.history[i].x0Hat),
        })),
    };
}

const figures = {
    mlp: mlpFigure(),
    cnn: cnnFigure(),
    transformer: transformerFigure(),
    diffusion: diffusionFigure(),
};
const file = path.join(pub, 'js/pages/home-figures.js');
const body = Object.entries(figures).map(([k, v]) => `    ${k}: ${JSON.stringify(v)},`).join('\n');
fs.writeFileSync(file, `// Written by scripts/home-figures.mjs in the NNvisual repo: outputs of the\n// shipped models on two MNIST test digits, one line of text and one seed.\nexport default {\n${body}\n};\n`);
console.log(`${file}: ${(fs.statSync(file).size / 1024).toFixed(1)} KB`);
