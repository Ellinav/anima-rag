const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const { LocalIndex, ItemSelector } = require('vectra');

test('reads legacy JSON vectors, preserves metadata and commits an update', async t => {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'anima-vectra-'));
    t.after(() => fs.rm(root, { recursive: true, force: true }));
    const items = ['13_1', '3_1'].map(id => ({ id, vector: [1, 0], norm: 1, metadata: { index: id, tags: ['Important'], text: `synthetic ${id}` } }));
    await fs.writeFile(path.join(root, 'index.json'), JSON.stringify({ version: 1, items, metadata_config: {} }));
    const index = new LocalIndex(root);
    assert.deepEqual(await index.listItems(), items);
    assert.deepEqual((await index.listItemsByMetadata({ index: { $nin: ['13_1'] } })).map(x => x.id), ['3_1']);
    assert.equal(ItemSelector.select({ tags: ['Important'] }, { tags: { $in: ['Important'] } }), true);
    assert.equal(ItemSelector.select({ tags: ['Other'] }, { tags: { $in: ['Important'] } }), false);
    assert.equal(ItemSelector.select({ tags: ['Important'] }, { tags: { $nin: ['Important'] } }), false);
    await index.insertItem({ id: 'new', vector: [0, 1], metadata: { text: 'new synthetic' } });
    const reopened = new LocalIndex(root);
    assert.equal((await reopened.listItems()).length, 3);
    const results = await reopened.queryItems([1, 0], '', 2, { index: { $nin: ['13_1', 'new'] } });
    assert.ok(results.some(x => x.item.id === '3_1'));
    assert.ok(!results.some(x => x.item.id === '13_1'));
});
