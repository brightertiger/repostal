---
description: How to split an address column in a CSV file into house number, street, city, postcode and country with Node.js and the repostal address parser. Free-text rows in, one column per part out.
---

# How to split an address column in a CSV file with Node.js

You have a CSV file with a free-text address column and want one column per part. This page reads the file, parses the column in one batch with repostal, and writes a new CSV.

```
npm install repostal
```

Node.js 22 or later is required (`engines` in the package). The model (82 MB) downloads on first use and is cached. The script has no other dependencies; it includes a small CSV reader and writer that handles quoted fields.

## Sample data

Ten invented addresses in real formats, with different separators, missing commas and mixed case. Save it as `addresses.csv` ([source](https://github.com/brightertiger/repostal/blob/main/examples/node/addresses.csv)).

```
id,name,address
1,Acme Ltd,"221B Baker Street, London NW1 6XE, UK"
2,Brasserie Paix,"Flat 4, 12 Rue de la Paix 75002 Paris France"
3,Hauptstadt GmbH,"Alexanderplatz 1, 10178 Berlin, Germany"
4,Mayor SL,Calle Mayor 5 28013 Madrid Spain
5,Fifth Ave Books,"350 5th Ave, New York, NY 10118, USA"
6,Pennsylvania Co,1600 pennsylvania ave nw washington dc 20500
7,Augusta Cafe,"Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil"
8,Shibuya KK,〒150-0002 東京都渋谷区渋谷2-21-1
9,Arbat OOO,"Новый Арбат 24, Москва, 119019, Россия"
10,Jianguomen Ltd,北京市朝阳区建国门外大街1号 100020
```

## The script

Save this as `split-address-csv.mjs` next to the CSV ([source](https://github.com/brightertiger/repostal/blob/main/examples/node/split-address-csv.mjs)) and run `node split-address-csv.mjs`. It writes `addresses_split.csv` and prints it.

```js
import { readFileSync, writeFileSync } from "node:fs";
import { Parser } from "repostal";

// Minimal CSV reader and writer. Handles quoted fields with commas and doubled quotes.
function readCsv(text) {
  const rows = [];
  let row = [], field = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(field); field = ""; }
    else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && text[i + 1] === "\n") i++;
      row.push(field); field = ""; rows.push(row); row = [];
    } else field += ch;
  }
  if (field !== "" || row.length) { row.push(field); rows.push(row); }
  return rows;
}

const quote = (v) => (/[",\n\r]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v);
const writeCsv = (rows) => rows.map((r) => r.map(quote).join(",")).join("\n") + "\n";

const [header, ...body] = readCsv(readFileSync("addresses.csv", "utf8"));
const col = header.indexOf("address");
const addresses = body.map((row) => row[col]);

const parser = await Parser.load();
const results = await parser.parseBatch(addresses); // same order as the rows

const parts = ["house_number", "road", "city", "postcode", "country"];
const out = [
  [...header, ...parts],
  ...body.map((row, i) => [...row, ...parts.map((p) => results[i].get(p) ?? "")]),
];
writeFileSync("addresses_split.csv", writeCsv(out));
await parser.close();

console.log(readFileSync("addresses_split.csv", "utf8"));
```

```
id,name,address,house_number,road,city,postcode,country
1,Acme Ltd,"221B Baker Street, London NW1 6XE, UK",221B,Baker Street,London,NW1 6XE,UK
2,Brasserie Paix,"Flat 4, 12 Rue de la Paix 75002 Paris France",12,Rue de la Paix,Paris,75002,France
3,Hauptstadt GmbH,"Alexanderplatz 1, 10178 Berlin, Germany",1,Alexanderplatz,Berlin,10178,Germany
4,Mayor SL,Calle Mayor 5 28013 Madrid Spain,5,Calle Mayor,Madrid,28013,Spain
5,Fifth Ave Books,"350 5th Ave, New York, NY 10118, USA",350,5th Ave,New York,10118,USA
6,Pennsylvania Co,1600 pennsylvania ave nw washington dc 20500,1600,pennsylvania ave nw,washington,20500,
7,Augusta Cafe,"Rua Augusta 1500, Consolação, São Paulo - SP, 01304-001, Brasil",1500,Rua Augusta,São Paulo,01304-001,Brasil
8,Shibuya KK,〒150-0002 東京都渋谷区渋谷2-21-1,2-21-1,,渋谷区,150-0002,
9,Arbat OOO,"Новый Арбат 24, Москва, 119019, Россия",24,Новый Арбат,Москва,119019,Россия
10,Jianguomen Ltd,北京市朝阳区建国门外大街1号 100020,1号,建国门外大街,北京市,100020,
```

`parseBatch` keeps the order of the input, so result `i` belongs to row `i`. `get(label)` returns `null` when a row has no such part, and the script writes an empty field. Row 6 has no country in the text, so the column is empty. The parser does not guess one.

Read the output with care. Row 8 (Japanese) has no `road`, and the `suburb` the parser found is not one of the five columns. Row 10 keeps `1号` as the house number. Pick the labels you need for your data; the full list is `parser.labels`.

## Limits

- The whole file is read into memory and parsed in one `parseBatch` call. For a very large file, read it in chunks of a few thousand rows and call `parseBatch` on each chunk with the same parser.
- Each worker thread loads its own copy of the model, about 310 MB of memory per thread for repostal-small. By default `parseBatch` uses the cores, at most 4. Set `threads` in `Parser.load` to change it, and call `await parser.close()` when you are done.
- `Parser.load("large")` is more accurate and slower, and downloads 524 MB the first time; the calls are the same.
- If your addresses are already in separate fields, or all follow one fixed template, a regular expression is simpler and faster.
- The CSV reader is minimal. For files with unusual quoting or encodings, use a CSV library for reading and writing and keep the `parseBatch` call.

See also: [Usage](usage.md), [parse international addresses in Node.js](parse-addresses-nodejs.md), [repostal on npm](https://www.npmjs.com/package/repostal), and the [type definitions](https://github.com/brightertiger/repostal/blob/main/js/src/index.d.ts) for the API.
