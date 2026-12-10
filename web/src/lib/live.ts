// Intraday prices on the public site: the data refresh stores index prices a few times a day while NSE is open.
// The Today payload carries them only while they are newer than the last close, so after the close run
// everything falls back to closes by itself.
import type { Today } from "@quantos/types";

export interface LivePrice {
  price: number;
  change_pct: number | null;
}

export function livePrice(today: Today | undefined, symbol: string): LivePrice | null {
  const q = today?.live?.quotes.find((x) => x.symbol === symbol);
  return q ? { price: q.ltp, change_pct: q.change_pct ?? null } : null;
}

/** "11:15 IST" for the last intraday update, or null when the site shows closes. */
export function liveTime(today: Today | undefined): string | null {
  if (!today?.live) return null;
  const d = new Date(today.live.ts);
  if (Number.isNaN(d.getTime())) return null;
  return `${new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "Asia/Kolkata" }).format(d)} IST`;
}
