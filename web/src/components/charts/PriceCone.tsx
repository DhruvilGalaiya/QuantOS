import type { Implied, OhlcPoint } from "@quantos/types";
import {
  AreaSeries,
  CandlestickSeries,
  ColorType,
  createChart,
  CrosshairMode,
  type IChartApi,
  type ISeriesApi,
  LineSeries,
  LineStyle,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import { useEffect, useMemo, useRef, useState } from "react";
import { impliedCone } from "@/lib/cone";
import { day, level } from "@/lib/format";
import { cssVar, useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";

const PERIODS = [
  { label: "1M", sessions: 21 },
  { label: "3M", sessions: 63 },
  { label: "6M", sessions: 126 },
  { label: "1Y", sessions: 260 },
  { label: "5Y", sessions: 1260 },
] as const;
type Period = (typeof PERIODS)[number]["label"];
type Kind = "line" | "candles";
type Palette = "site" | "vivid";

/** Exchange-terminal colours (sampled from a common crypto terminal): grid, crosshair and the vivid candle pair. */
const TERMINAL = { grid: "#22282f", crosshair: "#5e6673", label: "#434c5a", up: "#2ebd85", down: "#f6465d" };

type Bar = { time: string; open: number; high: number; low: number; close: number; prev?: number };
type Hover = { bar: Bar } | { time: string; band: [number, number] } | null;

const timeStr = (t: Time) =>
  typeof t === "string" ? t : typeof t === "number" ? new Date((t as UTCTimestamp) * 1000).toISOString().slice(0, 10) : `${t.year}-${String(t.month).padStart(2, "0")}-${String(t.day).padStart(2, "0")}`;

/** A saved chart preference (line or candles, candle colours), shared by every chart on the site. */
function usePref<T extends string>(key: string, initial: T, allowed: readonly T[]): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try {
      const s = window.localStorage.getItem(key) as T | null;
      return s && allowed.includes(s) ? s : initial;
    } catch {
      return initial;
    }
  });
  return [
    v,
    (n: T) => {
      setV(n);
      try {
        window.localStorage.setItem(key, n);
      } catch {
        /* private mode: not remembered */
      }
    },
  ];
}

const reduceMotion = () => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Daily prices with the option-implied ±1σ range drawn forward to expiry. Line or candles; hovering any day shows its
 * open, high, low, close, change from the day before and the day's range. Switching period glides instead of redrawing.
 * `lastValue={false}` hides the last close in the legend row when the price is already shown above the chart.
 */
export function PriceCone({ history, implied, height = 240, label, lastValue = true }: { history: OhlcPoint[]; implied: Implied | null | undefined; height?: number; label: string; lastValue?: boolean }) {
  const el = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const firstRange = useRef(true);
  const seriesRef = useRef<{ area: ISeriesApi<"Area">; candles: ISeriesApi<"Candlestick"> } | null>(null);
  const theme = useTheme((s) => s.theme);
  const [hover, setHover] = useState<Hover>(null);
  const [period, setPeriod] = usePref<Period>("quantos.chart.period", "3M", PERIODS.map((p) => p.label));
  const [kind, setKind] = usePref<Kind>("quantos.chart.kind", "line", ["line", "candles"]);
  const [palette, setPalette] = usePref<Palette>("quantos.chart.colours", "vivid", ["site", "vivid"]);

  const bars = useMemo<Bar[]>(
    () =>
      history.map((p, i) => {
        const close = p.value;
        const open = p.open ?? history[i - 1]?.value ?? close;
        return { time: p.time, close, open, high: Math.max(p.high ?? close, open, close), low: Math.min(p.low ?? close, open, close), prev: history[i - 1]?.value };
      }),
    [history],
  );
  const byTime = useMemo(() => new Map(bars.map((b) => [b.time, b])), [bars]);
  const cone = useMemo(() => (implied ? impliedCone(implied, history.at(-1)?.time) : null), [implied, history]);
  // the cone's future days extend the time axis past the last bar
  const futureDays = useMemo(() => (cone ? cone.upper.filter((p) => p.time > (history.at(-1)?.time ?? "")).length : 0), [cone, history]);

  // build the chart once per data set or theme; period, kind and colours are applied in place (no redraw)
  useEffect(() => {
    if (!el.current || !bars.length) return;
    const fg = cssVar("--foreground", el.current);
    const muted = cssVar("--muted-foreground", el.current);
    const saffron = cssVar("--accent-saffron", el.current);
    const dark = theme === "dark";
    const grid = dark ? TERMINAL.grid : cssVar("--line", el.current);
    const chart = createChart(el.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: "transparent" }, textColor: muted, fontFamily: "IBM Plex Sans", fontSize: 11, attributionLogo: false },
      grid: { vertLines: { color: grid }, horzLines: { color: grid } },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.1, bottom: 0.06 } },
      timeScale: { borderVisible: false, rightOffset: 0, lockVisibleTimeRangeOnResize: true },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: dark ? TERMINAL.crosshair : muted, width: 1, style: LineStyle.LargeDashed, labelBackgroundColor: dark ? TERMINAL.label : muted },
        horzLine: { color: dark ? TERMINAL.crosshair : muted, width: 1, style: LineStyle.LargeDashed, labelBackgroundColor: dark ? TERMINAL.label : muted },
      },
      handleScroll: false,
      handleScale: false,
      localization: { priceFormatter: (p: number) => level(p, 0), timeFormatter: (t: Time) => day(timeStr(t), true) },
    });
    const area = chart.addSeries(AreaSeries, {
      lineColor: fg,
      lineWidth: 2,
      topColor: dark ? "rgba(230,236,245,0.10)" : "rgba(20,30,50,0.08)",
      bottomColor: "rgba(0,0,0,0)",
      priceLineVisible: false,
      lastValueVisible: true,
      crosshairMarkerRadius: 4,
      crosshairMarkerBorderWidth: 2,
      crosshairMarkerBorderColor: dark ? "#181a20" : "#ffffff",
    });
    area.setData(bars.map((b) => ({ time: b.time, value: b.close })));
    const candles = chart.addSeries(CandlestickSeries, { priceLineVisible: true, priceLineStyle: LineStyle.LargeDashed, priceLineWidth: 1, lastValueVisible: true });
    candles.setData(bars.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
    const bandOpts = { color: saffron, lineWidth: 1, lineStyle: LineStyle.LargeDashed, priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false } as const;
    const up = cone ? chart.addSeries(LineSeries, bandOpts) : null;
    const lo = cone ? chart.addSeries(LineSeries, bandOpts) : null;
    if (cone && up && lo) {
      up.setData(cone.upper);
      lo.setData(cone.lower);
    }
    chart.subscribeCrosshairMove((p) => {
      if (!p.time) return setHover(null);
      const t = timeStr(p.time);
      const bar = byTime.get(t);
      if (bar) return setHover({ bar });
      const uv = up ? (p.seriesData.get(up) as { value: number } | undefined) : undefined;
      const lv = lo ? (p.seriesData.get(lo) as { value: number } | undefined) : undefined;
      setHover(uv && lv ? { time: t, band: [lv.value, uv.value] } : null);
    });
    chartRef.current = chart;
    seriesRef.current = { area, candles };
    firstRange.current = true; // a rebuilt chart snaps to its period instead of gliding from nothing
    return () => {
      chartRef.current = null;
      seriesRef.current = null;
      chart.remove();
    };
  }, [bars, byTime, cone, theme]);

  // line or candles, and the candle colours
  useEffect(() => {
    const s = seriesRef.current;
    if (!s || !el.current) return;
    const upC = palette === "vivid" ? TERMINAL.up : cssVar("--up", el.current);
    const downC = palette === "vivid" ? TERMINAL.down : cssVar("--down", el.current);
    s.candles.applyOptions({ visible: kind === "candles", upColor: upC, downColor: downC, wickUpColor: upC, wickDownColor: downC, borderVisible: false });
    s.area.applyOptions({ visible: kind === "line" });
    if (!reduceMotion()) el.current.animate([{ opacity: 0.35 }, { opacity: 1 }], { duration: 240, easing: "cubic-bezier(0.2, 0, 0, 1)" });
  }, [kind, palette, bars, theme]);

  // period: glide the visible window to the chosen span (the price axis follows)
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !bars.length) return;
    const sessions = PERIODS.find((p) => p.label === period)!.sessions;
    const lastIdx = bars.length - 1 + futureDays;
    const to = { from: Math.max(0, bars.length - sessions) - 0.5, to: lastIdx + 0.5 };
    const ts = chart.timeScale();
    const from = ts.getVisibleLogicalRange();
    if (firstRange.current || !from || reduceMotion()) {
      firstRange.current = false;
      ts.setVisibleLogicalRange(to);
      return;
    }
    let raf = 0;
    const t0 = performance.now();
    const ease = (x: number) => 1 - Math.pow(1 - x, 4);
    const step = (now: number) => {
      const k = ease(Math.min(1, (now - t0) / 420));
      ts.setVisibleLogicalRange({ from: from.from + (to.from - from.from) * k, to: from.to + (to.to - from.to) * k });
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [period, bars, futureDays, cone, theme]);

  const last = bars.at(-1);
  const shownBar = hover && "bar" in hover ? hover.bar : !hover && last ? last : null;
  const upC = palette === "vivid" ? TERMINAL.up : "var(--up)";
  const downC = palette === "vivid" ? TERMINAL.down : "var(--down)";

  return (
    <figure className="relative" aria-label={`${label}: daily prices${cone ? " with the option-implied range to expiry" : ""}`}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <div className="min-h-5 text-[12.5px] text-muted-foreground" aria-live="polite">
          {hover && "band" in hover ? (
            <span>
              {day(hover.time, true)} <span className="text-saffron">implied range {level(hover.band[0], 0)} – {level(hover.band[1], 0)}</span>
            </span>
          ) : (
            shownBar && <Legend bar={shownBar} up={upC} down={downC} showClose={!!hover || lastValue} />
          )}
        </div>
        <div className="flex items-center gap-3">
          {kind === "candles" && (
            <Segmented
              label="Candle colours"
              value={palette}
              onChange={setPalette}
              options={[
                { value: "vivid", node: <Swatch a={TERMINAL.up} b={TERMINAL.down} />, title: "Bright green and red" },
                { value: "site", node: <Swatch a="var(--up)" b="var(--down)" />, title: "The site's own green and red" },
              ]}
            />
          )}
          <Segmented
            label="Chart type"
            value={kind}
            onChange={setKind}
            options={[
              { value: "line", node: "Line" },
              { value: "candles", node: "Candles" },
            ]}
          />
          <Segmented label="Chart period" value={period} onChange={setPeriod} options={PERIODS.map((p) => ({ value: p.label, node: p.label }))} />
        </div>
      </div>
      <div ref={el} style={{ height }} />
    </figure>
  );
}

/** Date, open, high, low, close, change from the day before and the day's range, coloured by the day's direction. */
function Legend({ bar, up, down, showClose }: { bar: Bar; up: string; down: string; showClose: boolean }) {
  const colour = bar.close >= bar.open ? up : down;
  const chg = bar.prev ? (bar.close / bar.prev - 1) * 100 : null;
  const range = bar.open ? ((bar.high - bar.low) / bar.open) * 100 : null;
  const v = (k: string, n: string, c = colour) => (
    <span className="whitespace-nowrap">
      {k} <span className="num transition-colors duration-150" style={{ color: c }}>{n}</span>
    </span>
  );
  return (
    <span className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
      <span className="whitespace-nowrap text-foreground/80">{day(bar.time, true)}</span>
      {v("Open", level(bar.open))}
      {v("High", level(bar.high))}
      {v("Low", level(bar.low))}
      {showClose && v("Close", level(bar.close))}
      {chg != null && v("Change", `${chg >= 0 ? "+" : ""}${chg.toFixed(2)}%`, chg >= 0 ? up : down)}
      {range != null && v("Range", `${range.toFixed(2)}%`)}
    </span>
  );
}

function Swatch({ a, b }: { a: string; b: string }) {
  return (
    <span className="flex gap-0.5" aria-hidden>
      <span className="h-3 w-1.5 rounded-[1px]" style={{ background: a }} />
      <span className="h-3 w-1.5 rounded-[1px]" style={{ background: b }} />
    </span>
  );
}

/** A row of toggle buttons with a highlight that slides to the chosen one. */
function Segmented<T extends string>({ label, value, onChange, options }: { label: string; value: T; onChange: (v: T) => void; options: { value: T; node: React.ReactNode; title?: string }[] }) {
  const box = useRef<HTMLDivElement>(null);
  const [pill, setPill] = useState<{ x: number; w: number } | null>(null);
  useEffect(() => {
    const measure = () => {
      const b = box.current?.querySelector<HTMLElement>(`[data-v="${value}"]`);
      if (b) setPill({ x: b.offsetLeft, w: b.offsetWidth });
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, [value, options.length]);
  return (
    <div ref={box} className="relative flex rounded-[6px] bg-panel-2/50 p-0.5" role="group" aria-label={label}>
      {pill && (
        <span
          aria-hidden
          className="absolute top-0.5 bottom-0.5 rounded-[4px] bg-panel-2 shadow-[inset_0_0_0_1px_var(--line)] transition-[left,width] duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] motion-reduce:transition-none"
          style={{ left: pill.x, width: pill.w }}
        />
      )}
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          data-v={o.value}
          title={o.title}
          aria-label={o.title}
          aria-pressed={value === o.value}
          onClick={() => onChange(o.value)}
          className={cn(
            "relative z-10 inline-flex min-h-7 min-w-8 items-center justify-center rounded-[4px] px-2 text-[12px] font-medium transition-[color,transform] duration-150 active:scale-[0.96] pointer-coarse:min-h-11 pointer-coarse:min-w-11",
            value === o.value ? "text-foreground" : "text-muted-foreground hover:text-foreground",
          )}
        >
          {o.node}
        </button>
      ))}
    </div>
  );
}
