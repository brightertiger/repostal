---
description: How to parse international addresses in Node.js without building libpostal. One npm-installed parser reads UK, French, German, Russian, Japanese, Chinese, Brazilian and Arabic addresses in a single batch.
---

# How to parse international addresses in Node.js without building libpostal

You have addresses from several countries and scripts and want labelled parts without compiling a C library. repostal installs with npm, takes no country or language argument, and parses a mixed batch in one call. For a comparison with libpostal, see [repostal vs libpostal](libpostal-alternative.md); this page does not repeat it.

```
npm install repostal
```

Node.js 22 or later is required (`engines` in the package). The model (82 MB) downloads on first use and is cached. The install itself is large, about 650 MB of `node_modules`, almost all of it `onnxruntime-node`.

## Parse a mixed batch

Save this as `parse-addresses.mjs` ([source](https://github.com/brightertiger/repostal/blob/main/examples/node/parse-addresses.mjs)) and run `node parse-addresses.mjs`.

```js
import { Parser } from "repostal";

const addresses = [
  "221B Baker Street, London NW1 6XE, UK",
  "Flat 4, 12 Rue de la Paix 75002 Paris France",
  "Alexanderplatz 1, 10178 Berlin, Germany",
  "Новый Арбат 24, Москва, 119019, Россия",
  "〒150-0002 東京都渋谷区渋谷2-21-1",
  "北京市朝阳区建国门外大街1号 100020",
  "Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil",
  "شارع التحرير 10، القاهرة، مصر",
];

const parser = await Parser.load();
const results = await parser.parseBatch(addresses);

addresses.forEach((text, i) => {
  console.log(text);
  console.log("   ", JSON.stringify(results[i].toDict()));
});

console.log();
for (const c of results[3].components) {
  console.log(c.label, JSON.stringify(c.value), c.start, c.end, c.score.toFixed(3));
}

await parser.close();
```

```
221B Baker Street, London NW1 6XE, UK
    {"house_number":"221B","road":"Baker Street","city":"London","postcode":"NW1 6XE","country":"UK"}
Flat 4, 12 Rue de la Paix 75002 Paris France
    {"unit":"Flat 4","house_number":"12","road":"Rue de la Paix","postcode":"75002","city":"Paris","country":"France"}
Alexanderplatz 1, 10178 Berlin, Germany
    {"road":"Alexanderplatz","house_number":"1","postcode":"10178","city":"Berlin","country":"Germany"}
Новый Арбат 24, Москва, 119019, Россия
    {"road":"Новый Арбат","house_number":"24","city":"Москва","postcode":"119019","country":"Россия"}
〒150-0002 東京都渋谷区渋谷2-21-1
    {"postcode":"150-0002","state":"東京都","city":"渋谷区","suburb":"渋谷","house_number":"2-21-1"}
北京市朝阳区建国门外大街1号 100020
    {"city":"北京市","city_district":"朝阳区","road":"建国门外大街","house_number":"1号","postcode":"100020"}
Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil
    {"road":"Rua Augusta","house_number":"1500","city_district":"Consolação","city":"São Paulo","state":"SP","postcode":"01304-001","country":"Brasil"}
شارع التحرير 10، القاهرة، مصر
    {"road":"شارع التحرير 10","city":"القاهرة","country":"مصر"}

road "Новый Арбат" 0 11 0.555
house_number "24" 12 14 0.600
city "Москва" 16 22 0.996
postcode "119019" 24 30 1.000
country "Россия" 32 38 1.000
```

Values are the text as written, in the original script. Nothing is translated or normalised. `parseBatch` returns results in the order of the input.

Read the output with care. The Arabic row has the house number inside `road` (`شارع التحرير 10`). The Japanese row has no `road`; the labels are the ones libpostal uses, and a Japanese address is often split differently from a Western one. Check a sample of your own data before relying on it. The [usage page](usage.md#known-weak-spots) lists the known weak spots, including Japanese.

## Components, offsets and scores

The last lines of the output list every component of the Russian address. `value` is the input text from `start` to `end`. `score` is the lowest label probability among the component's words. The low scores on the road and house number mark the part the model was least sure about.

`start` and `end` count Unicode code points, as the Python package does, not UTF-16 code units. For text outside the Basic Multilingual Plane, slice with `Array.from(text).slice(start, end).join("")` and not `text.slice(start, end)`.

## Limits

- Parsing is asynchronous. `Parser.load()` and `parse` return promises.
- Each worker thread of `parseBatch` loads its own copy of the model, about 310 MB of memory per thread for repostal-small. Call `await parser.close()` when you are done.
- `Parser.load("large")` is more accurate and slower, and downloads 524 MB the first time; the calls are the same.
- Platforms: Linux x64 and arm64 (glibc), macOS arm64, Windows x64 and arm64. Elsewhere `Parser.load` rejects with an Error whose `code` is `"UNSUPPORTED_PLATFORM"`.
- It does not do address normalisation or expansion (`expand_address` in libpostal); see [when to stay with libpostal](libpostal-alternative.md#when-to-stay-with-libpostal).

See also: [Usage](usage.md), [split an address column in a CSV file with Node.js](split-address-csv-nodejs.md), [repostal on npm](https://www.npmjs.com/package/repostal), and the [type definitions](https://github.com/brightertiger/repostal/blob/main/js/src/index.d.ts) for the API.
