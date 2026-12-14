const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

const pluginDir = path.join(__dirname, "..");

test("index.js defers vectra and undici until they are actually needed", () => {
    const vectraEntry = require.resolve("vectra", { paths: [pluginDir] });
    const undiciEntry = require.resolve("undici", { paths: [pluginDir] });
    assert.equal(require.cache[vectraEntry], undefined);
    assert.equal(require.cache[undiciEntry], undefined);

    require("../index.js");

    assert.equal(
        require.cache[vectraEntry],
        undefined,
        "index.js must not require vectra at module load time",
    );
    assert.equal(
        require.cache[undiciEntry],
        undefined,
        "index.js must not require undici at module load time",
    );
});

test("lazy loader requires vectra on demand and memoizes the class", () => {
    const { getLocalIndex } = require("../lazy_vectra");
    const first = getLocalIndex();
    assert.equal(typeof first, "function");
    assert.equal(getLocalIndex(), first);
});
