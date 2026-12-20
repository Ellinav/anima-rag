const test = require("node:test");
const { after } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

// Use a disposable index directory; never touch plugins/anima-rag/data.
const bm25Root = fs.mkdtempSync(path.join(os.tmpdir(), "anima-bm25-ignore-"));
process.env.ANIMA_BM25_ROOT = bm25Root;
const bm25Engine = require("../bm25_engine");

after(() => fs.rmSync(bm25Root, { recursive: true, force: true }));

test("searchPipeline excludes ignored slice ids on the selected collection", async () => {
    const dbId = "ignore_filter_test";
    await bm25Engine.buildIndex(
        dbId,
        [
            { id: "1_1", index: "1_1", text: "小狐狸在森林里散步" },
            { id: "2_1", index: "2_1", text: "小狐狸在河边喝水" },
            { id: "3_1", index: "3_1", text: "小狐狸在山顶看星星" },
        ],
        [],
        "chat",
    );

    const results = await bm25Engine.searchPipeline(
        "小狐狸",
        [{ dbId, dictionary: [] }],
        10,
        "chat",
        ["2_1"],
        dbId,
    );

    const indexes = results.map((item) => String(item.index));
    assert.ok(indexes.length >= 2, `expected >= 2 results, got ${indexes.length}`);
    assert.ok(!indexes.includes("2_1"), `ignored slice leaked: ${indexes.join(",")}`);
    assert.ok(indexes.includes("1_1"), `missing 1_1: ${indexes.join(",")}`);
    assert.ok(indexes.includes("3_1"), `missing 3_1: ${indexes.join(",")}`);
});

test("searchPipeline keeps ignored slices for a different collection", async () => {
    const dbId = "ignore_filter_other_collection";
    await bm25Engine.buildIndex(
        dbId,
        [{ id: "4_1", index: "4_1", text: "小狐狸在屋顶晒太阳" }],
        [],
        "chat",
    );

    const results = await bm25Engine.searchPipeline(
        "小狐狸",
        [{ dbId, dictionary: [] }],
        10,
        "chat",
        ["4_1"],
        "another_collection",
    );

    assert.ok(results.some((item) => String(item.index) === "4_1"));
});
