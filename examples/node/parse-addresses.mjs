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
