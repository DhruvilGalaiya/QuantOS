// The QuantOS update schedule: which data run is due at a given moment. Pure functions, no I/O, so the rules
// can be tested without Cloudflare or GitHub. The times live in ../schedule.json (docs/live-updates-plan.md).
import schedule from "../schedule.json" with { type: "json" };

export type Market = "india" | "us";

export interface Slot {
  market: Market;
  at: string;            // local time of that market, HH:MM (IST for India, New York time for the US)
  mode: string;          // run label; the backup looks for a successful run with label `after`
  jobs: string;          // quantos_platform.jobs to run, in order
  after?: string;        // backup only: start this slot only if no `after` run succeeded today
  label?: string;        // plain words for the Data status page
}

// one schedule for the Worker and the Data status page
export const SLOTS: Slot[] = schedule.slots as Slot[];

const ZONE: Record<Market, string> = { india: "Asia/Kolkata", us: "America/New_York" };

/** Weekday (0 = Sunday), date (YYYY-MM-DD) and minutes since midnight in a market's own time zone. */
export function localTime(now: Date, market: Market): { weekday: number; date: string; minutes: number } {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat("en-US", {
      timeZone: ZONE[market], weekday: "short", year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    }).formatToParts(now).map((p) => [p.type, p.value]),
  );
  const weekday = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].indexOf(parts.weekday);
  return { weekday, date: `${parts.year}-${parts.month}-${parts.day}`, minutes: Number(parts.hour) * 60 + Number(parts.minute) };
}

const toMinutes = (hhmm: string) => Number(hhmm.slice(0, 2)) * 60 + Number(hhmm.slice(3, 5));

/** Slots due now: weekdays only, within `windowMin` minutes after the slot's time (the timer ticks every
 *  minute; the window covers a skipped tick, and the caller skips a slot that already started). */
export function dueSlots(now: Date, windowMin = 4, slots: Slot[] = SLOTS): Slot[] {
  return slots.filter((s) => {
    const t = localTime(now, s.market);
    const d = t.minutes - toMinutes(s.at);
    return t.weekday >= 1 && t.weekday <= 5 && d >= 0 && d < windowMin;
  });
}

/** Midnight of the slot's local date, as an ISO instant (runs created after it count as "today"). */
export function startOfLocalDay(now: Date, market: Market): string {
  const { date, minutes } = localTime(now, market);
  const sinceMidnight = minutes * 60_000 + now.getUTCSeconds() * 1000 + now.getUTCMilliseconds();
  const t = new Date(now.getTime() - sinceMidnight);
  return date && !Number.isNaN(t.getTime()) ? t.toISOString() : now.toISOString();
}
