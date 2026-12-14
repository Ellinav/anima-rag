const zlib = require("node:zlib");

function looksLikeTextPayload(buffer) {
    const text = buffer.subarray(0, 64).toString("utf8").trimStart();
    return (
        text.startsWith("{") ||
        text.startsWith("[") ||
        text.startsWith("<") ||
        text.startsWith("data:") ||
        text.startsWith("error") ||
        text.startsWith("Error")
    );
}

function decodeResponseBuffer(input, contentEncoding = "") {
    const buffer = Buffer.isBuffer(input) ? input : Buffer.from(input);
    const encoding = String(contentEncoding).toLowerCase();

    // zstd frame magic: 28 B5 2F FD. Undici may leave this payload compressed.
    if (
        buffer.length >= 4 &&
        buffer[0] === 0x28 &&
        buffer[1] === 0xb5 &&
        buffer[2] === 0x2f &&
        buffer[3] === 0xfd
    ) {
        if (typeof zlib.zstdDecompressSync !== "function") {
            throw new Error(
                "上游返回了 zstd 压缩响应，但当前 Node.js 不支持 zstd 解压；请升级 Node.js 或在代理上游禁用 zstd。",
            );
        }
        return zlib.zstdDecompressSync(buffer);
    }

    // gzip magic: 1F 8B. Detection by bytes avoids decompressing a body that
    // undici has already decoded while retaining the content-encoding header.
    if (buffer.length >= 2 && buffer[0] === 0x1f && buffer[1] === 0x8b) {
        return zlib.gunzipSync(buffer);
    }

    // Brotli and deflate do not have a reliable frame signature. Only try
    // them when the payload is still compressed rather than readable text.
    if (!looksLikeTextPayload(buffer)) {
        if (encoding.includes("br")) {
            return zlib.brotliDecompressSync(buffer);
        }
        if (encoding.includes("deflate")) {
            try {
                return zlib.inflateSync(buffer);
            } catch {
                return zlib.inflateRawSync(buffer);
            }
        }
    }

    return buffer;
}

async function readResponseText(response) {
    const compressed = Buffer.from(await response.arrayBuffer());
    const decoded = decodeResponseBuffer(
        compressed,
        response.headers.get("content-encoding") || "",
    );
    return decoded.toString("utf8").replace(/^\uFEFF/, "");
}

async function readResponseJson(response) {
    const text = await readResponseText(response);
    try {
        return JSON.parse(text);
    } catch (error) {
        const preview = text.replace(/\s+/g, " ").trim().slice(0, 240);
        const encoding = response.headers.get("content-encoding") || "identity";
        throw new Error(
            `API 返回了无效 JSON（HTTP ${response.status}，Content-Encoding: ${encoding}）：${preview || "<空响应>"}`,
            { cause: error },
        );
    }
}

module.exports = {
    decodeResponseBuffer,
    readResponseText,
    readResponseJson,
};
