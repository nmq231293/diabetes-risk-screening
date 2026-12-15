"use strict";

// The frozen model in the browser: form -> BRFSS codes -> decoded features -> trees.
// Mirrors api/schemas.py, api/mapper.py, preprocessing/ and features/builder.py. Every rule, code, limit and tree
// comes from model.json (exported from the Python bundle); tests/test_static_demo.py checks both sides agree.
(function (root) {
  const f32 = Math.fround; // the pipeline stores decoded values and tree sums as float32
  const known = (v) => v !== undefined && v !== null;
  const between = (v, [lo, hi]) => v >= lo && v <= hi;
  const roundUp = (v) => Math.ceil(Number(v.toFixed(6))); // survey rule for weight
  const roundDown = (v) => Math.floor(Number(v.toFixed(6))); // survey rule for height

  function createModel(m) {
    const { form: spec, pipeline, info } = m;
    const lim = spec.limits;
    const drinkers = Object.keys(lim.alcohol_days); // per_week, per_month
    const isDrinker = (d) => drinkers.includes(d.alcohol_frequency);

    // ---------- input checks (api/schemas.py) ----------

    function bmiOf(d) {
      let kg;
      let cm;
      if (d.weight_unit === "kg") kg = roundUp(d.weight);
      else if (d.weight_unit === "lb") kg = roundUp(d.weight) * spec.lb_to_kg;
      if (d.height_unit === "cm") cm = roundDown(d.height_cm);
      else if (d.height_unit === "ft_in") cm = d.height_ft * 30.48 + roundDown(d.height_in) * 2.54;
      if (!known(kg) || !known(cm)) return null;
      const metres = cm / 100;
      return kg / (metres * metres);
    }

    function validate(d) {
      const errors = [];
      const fail = (field, msg) => errors.push({ loc: ["body", field], msg });
      const isNumber = (v) => typeof v === "number" && Number.isFinite(v);

      for (const field of Object.keys(d)) if (!spec.fields.includes(field)) fail(field, "unknown field");
      if (!Number.isInteger(d.age) || !between(d.age, lim.age)) fail("age", `age must be a whole number from ${lim.age[0]} to ${lim.age[1]}`);
      for (const [field, options] of Object.entries(spec.options)) {
        if (known(d[field]) ? !options.includes(d[field]) : field === "sex") fail(field, "please choose one of the options");
      }
      for (const field of Object.keys(spec.day_counts)) {
        if (known(d[field]) && d[field] !== "unknown" && !(Number.isInteger(d[field]) && between(d[field], lim.days))) {
          fail(field, `must be a whole number from ${lim.days[0]} to ${lim.days[1]}`);
        }
      }

      const weightRange = lim.weight[d.weight_unit];
      if (weightRange) {
        if (!isNumber(d.weight) || !between(roundUp(d.weight), weightRange)) {
          fail("weight", `weight (${d.weight_unit}) must be between ${weightRange[0]} and ${weightRange[1]}`);
        }
      } else if (known(d.weight)) fail("weight", "weight must be empty unless a unit is chosen");

      if (d.height_unit === "cm") {
        if (!isNumber(d.height_cm) || !between(roundDown(d.height_cm), lim.height_cm)) {
          fail("height_cm", `height must be between ${lim.height_cm[0]} and ${lim.height_cm[1]} cm`);
        }
      } else if (known(d.height_cm)) fail("height_cm", "must be empty unless the unit is centimetres");
      if (d.height_unit === "ft_in") {
        const ftOk = Number.isInteger(d.height_ft) && between(d.height_ft, lim.height_ft);
        if (!ftOk) fail("height_ft", `feet must be between ${lim.height_ft[0]} and ${lim.height_ft[1]}`);
        if (!isNumber(d.height_in) || d.height_in < 0 || d.height_in >= 12) fail("height_in", "inches must be from 0 to less than 12");
        else if (ftOk && !between(d.height_ft * 12 + roundDown(d.height_in), lim.height_total_in)) {
          fail("height_in", `total height must be between ${lim.height_total_in[0]} and ${lim.height_total_in[1]} inches`);
        }
      } else {
        for (const field of ["height_ft", "height_in"]) if (known(d[field])) fail(field, "must be empty unless the unit is feet and inches");
      }

      if (isDrinker(d)) {
        const range = lim.alcohol_days[d.alcohol_frequency];
        if (!Number.isInteger(d.alcohol_days) || !between(d.alcohol_days, range)) {
          fail("alcohol_days", `must be a whole number from ${range[0]} to ${range[1]}`);
        }
      } else if (known(d.alcohol_days)) fail("alcohol_days", "only asked when you drank in the past 30 days");
      for (const [field, max] of Object.entries(lim.drinks)) {
        if (!known(d[field])) continue;
        const min = field === "drinks_per_occasion" ? 1 : 0;
        if (!isDrinker(d)) fail(field, "only asked when you drank in the past 30 days");
        else if (d[field] !== "unknown" && !(Number.isInteger(d[field]) && between(d[field], [min, max]))) {
          fail(field, `must be a whole number from ${min} to ${max} (choose "Don't know" if unsure)`);
        }
      }
      if (errors.length) return errors;

      const bmi = bmiOf(d);
      if (bmi !== null && !(bmi >= lim.bmi[0] && bmi < lim.bmi[1])) {
        return [{ loc: ["body"], msg: `weight and height give a BMI of ${bmi.toFixed(1)}, outside the plausible range ${lim.bmi[0]}-${lim.bmi[1]}; please check both values` }];
      }
      return spec.required.filter((f) => !known(d[f]) && (!(f in lim.drinks) || isDrinker(d)))
        .map((f) => ({ loc: ["body", f], msg: "answer required by the model" }));
    }

    // ---------- form -> BRFSS codes (api/mapper.py) ----------

    function toCodes(d) {
      const codes = { _AGE80: Math.min(d.age, 80) };
      const unknownCode = (column) => spec.dont_know[column];
      const count = (value, column) => (!known(value) ? NaN : value === "unknown" ? unknownCode(column) : value === 0 ? 88 : value);

      for (const [field, [column, options]] of Object.entries(spec.categorical)) {
        const value = d[field];
        codes[column] = !known(value) ? NaN : value === "unknown" ? unknownCode(column) : options[value];
      }
      for (const [field, column] of Object.entries(spec.day_counts)) codes[column] = count(d[field], column);

      codes.WEIGHT2 = d.weight_unit === "kg" ? 9000 + roundUp(d.weight)
        : d.weight_unit === "lb" ? roundUp(d.weight)
          : d.weight_unit === "unknown" ? unknownCode("WEIGHT2") : NaN;
      codes.HEIGHT3 = d.height_unit === "cm" ? 9000 + roundDown(d.height_cm)
        : d.height_unit === "ft_in" ? d.height_ft * 100 + roundDown(d.height_in)
          : d.height_unit === "unknown" ? unknownCode("HEIGHT3") : NaN;
      codes.ALCDAY4 = d.alcohol_frequency === "per_week" ? 100 + d.alcohol_days
        : d.alcohol_frequency === "per_month" ? 200 + d.alcohol_days
          : d.alcohol_frequency === "none" ? 888
            : d.alcohol_frequency === "unknown" ? unknownCode("ALCDAY4") : NaN;
      for (const [field, column] of Object.entries(spec.drink_counts)) codes[column] = isDrinker(d) ? count(d[field], column) : NaN;
      return codes;
    }

    // ---------- codes -> features (preprocessing/cleaning.py, plausibility.py, features/builder.py) ----------

    function decode(v, rule) {
      const zero = (rule.zero || []).includes(v);
      switch (rule.kind) {
        case "categorical":
          if (rule.recode && String(v) in rule.recode) return rule.recode[String(v)];
          return rule.valid.includes(v) ? v : NaN;
        case "count": case "numeric": case "scaled":
          return zero ? 0 : between(v, rule.range) ? v / (rule.divisor || 1) : NaN;
        case "alcohol_days":
          return zero ? 0 : between(v, [101, 107]) ? ((v - 100) * 30) / 7 : between(v, [201, 230]) ? v - 200 : NaN;
        case "weight_kg":
          return between(v, [50, 776]) ? v * spec.lb_to_kg : between(v, [9023, 9352]) ? v - 9000 : NaN;
        case "height_cm":
          if (between(v, [200, 711]) && v % 100 < 12) return Math.floor(v / 100) * 30.48 + (v % 100) * 2.54;
          return between(v, [9061, 9998]) ? v - 9000 : NaN;
        default:
          throw new Error(`unknown rule ${rule.kind}`);
      }
    }

    function toFeatures(codes) {
      const x = {};
      for (const [column, rule] of Object.entries(pipeline.decoding)) {
        let value = decode(codes[column], rule);
        for (const [source, skipCodes] of Object.entries(rule.zero_if || {})) {
          if (Number.isNaN(codes[column]) && skipCodes.includes(codes[source])) value = 0; // skipped by design
        }
        x[column] = f32(value);
      }
      for (const [column, range] of Object.entries(pipeline.plausibility.ranges)) if (!between(x[column], range)) x[column] = NaN;
      if (pipeline.plausibility.drinker_zero_drinks && x.ALCDAY4 > 0 && x.AVEDRNK4 === 0) x.AVEDRNK4 = NaN;
      for (const column of pipeline.binary) x[column] = x[column] === 1 ? 1 : x[column] === 2 ? 0 : NaN;
      const metres = x.HEIGHT3 / 100;
      const bmi = x.WEIGHT2 / (metres * metres);
      x.BMI = bmi >= pipeline.plausibility.bmi[0] && bmi < pipeline.plausibility.bmi[1] ? f32(bmi) : NaN;
      return pipeline.matrix.map(([column, level]) => {
        if (level === undefined) return x[column];
        return (level === null ? Number.isNaN(x[column]) : x[column] === level) ? 1 : 0;
      });
    }

    // ---------- trees (XGBoost, binary:logistic) ----------

    function probability(d) {
      const x = toFeatures(toCodes(d));
      let margin = f32(-Math.log(1 / f32(m.trees.base_score) - 1));
      for (const [feature, value, left, missingLeft] of m.trees.nodes) {
        let i = 0;
        while (feature[i] >= 0) {
          const v = x[feature[i]];
          const goLeft = Number.isNaN(v) ? missingLeft[i] === 1 : v < value[i];
          i = left[i] + (goLeft ? 0 : 1); // XGBoost stores the right child next to the left one
        }
        margin = f32(margin + value[i]);
      }
      return f32(1 / (1 + Math.exp(-margin)));
    }

    function predict(d) {
      const detail = validate(d);
      if (detail.length) return { detail };
      const p = probability(d);
      const bands = info.risk_bands;
      return {
        result: {
          probability: p,
          risk_band: bands.find((b) => p >= b.min_prob && p < b.max_prob) || bands[bands.length - 1],
          thresholds: info.thresholds,
          flagged: Object.fromEntries(Object.entries(info.thresholds).map(([k, t]) => [k, p >= t])),
          unknown_answers: spec.required.filter((f) => d[f] === "unknown"),
          model_name: info.model_name,
          model_version: info.version,
          disclaimer: info.disclaimer,
        },
      };
    }

    // float32 cut points and leaf values, once
    for (const tree of m.trees.nodes) tree[1] = Float32Array.from(tree[1]);
    return { predict, validate, info };
  }

  if (typeof module !== "undefined" && module.exports) { // Node: tests
    module.exports = { createModel };
    return;
  }
  let model = null;
  root.diabetesBackend = {
    privacy: "Your answers stay on this device: the model runs in your browser and nothing is sent.",
    async load() {
      const response = await fetch("model.json");
      if (!response.ok) throw new Error("The model file could not be loaded, so no estimate can be made.");
      model = createModel(await response.json());
      return model.info;
    },
    async predict(data) { return model.predict(data); },
  };
})(globalThis);
