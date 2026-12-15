"use strict";
// node run.js model.json < forms.json > results.json (used by the parity check)
const fs = require("node:fs");
const path = require("node:path");
const { createModel } = require(path.join(__dirname, "engine.js"));

const model = createModel(JSON.parse(fs.readFileSync(process.argv[2], "utf8")));
const forms = JSON.parse(fs.readFileSync(0, "utf8"));
fs.writeFileSync(1, JSON.stringify(forms.map((form) => model.predict(form))));
