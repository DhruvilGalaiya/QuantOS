// node --test src/schedule.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { dueSlots, startOfLocalDay } from "./schedule.ts";

const at = (iso: string) => dueSlots(new Date(iso)).map((s) => `${s.mode} ${s.at}`);

test("Indian slots fire on time in IST, within the window, on weekdays only", () => {
  assert.deepEqual(at("2026-12-11T03:46:00Z"), ["india-prices 09:16"]);      // Fri 09:16 IST
  assert.deepEqual(at("2026-12-11T03:49:00Z"), ["india-prices 09:16"]);      // 3 min late: still due
  assert.deepEqual(at("2026-12-11T03:50:00Z"), []);                          // window over
  assert.deepEqual(at("2026-12-11T10:20:00Z"), ["india-close 15:50"]);
  assert.deepEqual(at("2026-12-11T12:30:00Z"), ["backup 18:00"]);
  assert.deepEqual(at("2026-12-12T03:46:00Z"), []);                          // Saturday
});

test("US slots follow New York time through daylight saving", () => {
  assert.deepEqual(at("2026-12-11T15:30:00Z"), ["us-prices 10:30"]);         // winter: 21:00 IST
  assert.deepEqual(at("2026-07-10T14:30:00Z"), ["us-prices 10:30"]);         // summer: 20:00 IST
  assert.deepEqual(at("2026-12-11T21:15:00Z"), ["us-close 16:15"]);          // Fri 16:15 NY = Sat 02:45 IST
});

test("today starts at local midnight", () => {
  assert.equal(startOfLocalDay(new Date("2026-12-11T12:30:00Z"), "india"), "2026-12-10T18:30:00.000Z");
});
