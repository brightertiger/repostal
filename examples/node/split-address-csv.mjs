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
