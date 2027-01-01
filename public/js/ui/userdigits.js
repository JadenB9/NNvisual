// The digits a visitor draws to train on: { label: 0 to 9, px: 784 numbers from 0 to 255 }.
export const MAX_EXAMPLES = 500;

const wellFormed = (e) => e && Number.isInteger(e.label) && e.label >= 0 && e.label <= 9
    && Array.isArray(e.px) && e.px.length === 784
    && e.px.every((v) => Number.isFinite(v) && v >= 0 && v <= 255);

export function cleanExamples(list) {
    return list.filter(wellFormed).slice(0, MAX_EXAMPLES);
}

// An import adds to the digits that are there. One that is there already stays
// once, so reading the same export twice changes nothing.
export function addExamples(have, list) {
    const key = (e) => JSON.stringify([e.label, e.px]);
    const seen = new Set(have.map(key));
    const examples = have.slice();
    let same = 0;
    for (const e of list) {
        if (!wellFormed(e)) continue;
        if (seen.has(key(e))) {
            same++;
        } else if (examples.length < MAX_EXAMPLES) {
            seen.add(key(e));
            examples.push({ label: e.label, px: e.px });
        }
    }
    const added = examples.length - have.length;
    return { examples, added, same, skipped: list.length - added - same };
}
