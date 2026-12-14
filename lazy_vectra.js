// Lazy Vectra loader: keeps the (large) vectra dependency out of the plugin's
// startup path. It is only needed once a vector collection is actually opened.
let LocalIndex = null;

function getLocalIndex() {
    if (!LocalIndex) {
        ({ LocalIndex } = require("vectra"));
    }
    return LocalIndex;
}

module.exports = { getLocalIndex };
