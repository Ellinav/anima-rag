const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { randomUUID } = require('node:crypto');
const engine = require('../bm25_engine');

for (const batch of [false, true]) {
    test(`prepare dictionary once per ${batch ? 'batch' : 'full'} build`, async t => {
        const id = randomUUID();
        const file = path.join(__dirname, '..', 'data', 'bm25_indexes', `${id}.json`);
        t.after(() => {
            engine.activeIndexes.delete(id);
            fs.rmSync(file, { force: true });
        });
        let reads = 0;
        const dictionary = [
            { get triggers() { reads++; return [' iris ', '']; }, indexWords: ['flower', 'flower'] },
            { trigger: 'rose，iris|tulip', index: 'flower, plant' },
        ];
        const rows = Array.from({ length: 64 }, (_, i) => ({ id: `d${i}`, index: i, text: ['iris', 'rose', 'plant'][i] || 'other', timestamp: i + 1 }));
        if (batch) await engine.buildIndexBatch(id, rows, { dictionary });
        else await engine.buildIndex(id, rows, dictionary);
        const stored = Object.values(JSON.parse(fs.readFileSync(file, 'utf8')).storedFields);
        assert.equal(stored.length, rows.length);
        for (const row of stored.slice(0, 3)) assert.deepEqual(row.tags, ['flower', 'plant']);
        assert.deepEqual(stored[3].tags, []);
        assert.deepEqual(engine.activeIndexes.get(id).search('flower').map(hit => hit.id).sort(), ['d0', 'd1', 'd2']);
        assert.ok(reads < rows.length, 'rule lookups should not scale with document count');
    });
}
