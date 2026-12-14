const test = require("node:test");
const assert = require("node:assert/strict");
const zlib = require("node:zlib");
const {
    decodeResponseBuffer,
    readResponseJson,
} = require("../response_decoder");

function jsonResponse(buffer, encoding = "") {
    const headers = encoding ? { "content-encoding": encoding } : {};
    return new Response(buffer, { status: 200, headers });
}

test("decodes a zstd JSON response using its frame signature", async (t) => {
    if (typeof zlib.zstdCompressSync !== "function") {
        t.skip("This Node.js build has no zstd support");
        return;
    }
    const payload = Buffer.from(JSON.stringify({ choices: [{ message: { content: "ok" } }] }));
    const response = jsonResponse(zlib.zstdCompressSync(payload), "zstd");
    assert.deepEqual(await readResponseJson(response), {
        choices: [{ message: { content: "ok" } }],
    });
});

test("decodes gzip JSON even without a content-encoding header", async () => {
    const payload = Buffer.from(JSON.stringify({ ok: true }));
    const response = jsonResponse(zlib.gzipSync(payload));
    assert.deepEqual(await readResponseJson(response), { ok: true });
});

test("does not decode an already decoded gzip response twice", async () => {
    const response = jsonResponse(Buffer.from('{"ok":true}'), "gzip");
    assert.deepEqual(await readResponseJson(response), { ok: true });
});

test("leaves plain JSON unchanged", () => {
    const input = Buffer.from('{"choices":[]}');
    assert.deepEqual(decodeResponseBuffer(input, "identity"), input);
});
