import { Logo } from "@/components/Logo";
import { ChevronsLeft, ChevronsRight, Moon, Search, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router";
import { CommandPalette } from "@/components/CommandPalette";
import { useRoute } from "@/lib/api";
import { useLiveTicks } from "@/lib/auth";
import { livePrice, liveTime } from "@/lib/live";
import { day, level, pct, tone } from "@/lib/format";
import { ALL_NAV, NAV } from "@/lib/nav";
import { useTheme } from "@/lib/theme";
import { cn } from "@/lib/utils";

function MarketStatus() {
  const { data } = useRoute("meta");
  const { data: today } = useRoute("today");
  const { ticks, connected } = useLiveTicks();
  if (!data) return null;
  const intraday = data.mode === "static" && liveTime(today) != null;
  const live = data.mode !== "static";
  const open = live && (ticks?.market_open ?? data.market_open);
  const streaming = ticks != null && connected;
  if (!live && !intraday) return null; // public site between updates: the header's "Close of …" says enough
  return (
    <span
      className="flex items-center gap-2 text-muted-foreground"
      title={live ? (streaming ? "Live prices from Upstox" : undefined) : "Prices update about every two hours while NSE is open"}
    >
      <span className={cn("size-1.5 rounded-full", open || intraday ? "bg-up" : "bg-faint", streaming && open && "live-dot")} aria-hidden />
      {open ? (streaming ? "Live, NSE open" : "NSE open") : live ? "NSE closed" : "Intraday prices"}
    </span>
  );
}

/** Owner mode: the same strip, fed by the live stream (a soft flash marks each new price). */
function LiveTicker() {
  const { ticks } = useLiveTicks();
  if (!ticks?.quotes.length) return null;
  return (
    <ul className="hidden items-center gap-5 font-mono text-[12.5px] lg:flex" aria-label="Live index prices" aria-live="off">
      {ticks.quotes.map((q) => (
        <li key={q.symbol} className="flex items-baseline gap-2">
          <span className="text-muted-foreground">{q.name}</span>
          <span key={q.ltp} className="num tick-flash">{level(q.ltp)}</span>
          {q.symbol !== "INDIA_VIX" && (
            <span className={cn("num", { up: "text-up", down: "text-down", flat: "text-muted-foreground" }[tone(q.change_pct)])}>
              {pct(q.change_pct, 2, true)}
            </span>
          )}
        </li>
      ))}
    </ul>
  );
}

function Ticker() {
  const { data } = useRoute("today");
  const { ticks } = useLiveTicks();
  if (ticks?.quotes.length) return <LiveTicker />;
  if (!data?.indices.length) return null;
  const vix = data.indices.find((i) => i.vol.vix != null)?.vol.vix;
  const liveVix = livePrice(data, "INDIA_VIX")?.price;
  return (
    <ul className="hidden items-center gap-5 font-mono text-[12.5px] lg:flex" aria-label={data.live ? "Index levels, intraday" : "Index levels at last close"}>
      {data.indices.map((i) => {
        const p = livePrice(data, i.symbol) ?? { price: i.market.close, change_pct: i.market.change_pct };
        return (
          <li key={i.symbol} className="flex items-baseline gap-2">
            <span className="text-muted-foreground">{i.name}</span>
            <span className="num">{level(p.price)}</span>
            <span className={cn("num", { up: "text-up", down: "text-down", flat: "text-muted-foreground" }[tone(p.change_pct)])}>{pct(p.change_pct, 2, true)}</span>
          </li>
        );
      })}
      {(liveVix ?? vix) != null && (
        <li className="flex items-baseline gap-2">
          <span className="text-muted-foreground">India VIX</span>
          <span className="num">{level(liveVix ?? vix! * 100, 2)}</span>
        </li>
      )}
    </ul>
  );
}

function Rail({ className, onCollapse }: { className?: string; onCollapse?: () => void }) {
  return (
    <nav aria-label="Pages" className={className}>
      {NAV.map((g, gi) => (
        <div key={g.group} className="mb-6">
          <div className="mb-1.5 flex items-center justify-between pl-3 pr-2">
            <p className="text-[12px] text-faint">{g.group}</p>
            {gi === 0 && onCollapse && (
              <button
                type="button"
                onClick={onCollapse}
                aria-label="Hide the side panel"
                title="Hide the side panel"
                className="grid size-6 place-items-center rounded-sm text-faint transition-colors hover:bg-panel-2 hover:text-foreground active:scale-95"
              >
                <ChevronsLeft className="size-4" aria-hidden />
              </button>
            )}
          </div>
          <ul>
            {g.items.map((it) => (
              <li key={it.to}>
                <NavLink
                  to={it.to}
                  className={({ isActive }) =>
                    cn(
                      "group flex items-center gap-2.5 rounded-sm border-l-2 border-transparent px-3 py-1.5 text-[13.5px] text-muted-foreground transition-colors hover:text-foreground",
                      isActive && "border-saffron bg-panel-2 text-foreground",
                    )
                  }
                >
                  <it.icon className="size-4 shrink-0 opacity-80" aria-hidden />
                  <span className="truncate">{it.label}</span>
                  {!it.ready && <span className="ml-auto text-[11px] text-faint">soon</span>}
                </NavLink>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}

/** Whether the side panel is open, remembered across pages and visits. */
function useRailOpen(): [boolean, (open: boolean) => void] {
  const [open, setOpen] = useState(() => typeof window === "undefined" || window.localStorage.getItem("quantos.rail") !== "closed");
  const set = (v: boolean) => {
    setOpen(v);
    try {
      window.localStorage.setItem("quantos.rail", v ? "open" : "closed");
    } catch {
      /* private mode: just not remembered */
    }
  };
  return [open, set];
}

/** "g" then a page key jumps to that page (g t = Today, g r = Regimes, ...). */
function useGoShortcuts() {
  const navigate = useNavigate();
  useEffect(() => {
    let armed = 0;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || t.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(t.tagName)) return;
      if (e.key === "g") {
        armed = Date.now();
        return;
      }
      if (Date.now() - armed < 1200) {
        const hit = ALL_NAV.find((n) => n.key === e.key);
        if (hit) navigate(hit.to);
        armed = 0;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [navigate]);
}

export function Shell() {
  const { theme, toggle } = useTheme();
  const [paletteOpen, setPaletteOpen] = useState(false);
  const { data: today } = useRoute("today");
  const [railOpen, setRailOpen] = useRailOpen();
  useGoShortcuts();

  return (
    <div className="min-h-dvh">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-3 focus:top-3 focus:z-50 focus:bg-panel focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="sticky top-0 z-30 border-b border-line bg-background/90 backdrop-blur supports-[backdrop-filter]:bg-background/75">
        <div className="flex h-12 items-center gap-6 px-4 md:px-5">
          <NavLink to="/" className="flex items-center gap-2" aria-label="QuantOS home">
            <Logo className="size-6" />
            <span className="font-display text-[17px] font-semibold tracking-tight">QuantOS</span>
          </NavLink>
          <Ticker />
          <div className="ml-auto flex items-center gap-4 text-[12.5px]">
            <MarketStatus />
            {liveTime(today) ? (
              <span className="hidden text-muted-foreground sm:inline">Prices at {liveTime(today)}</span>
            ) : (
              today?.as_of && <span className="hidden text-muted-foreground sm:inline">Close of {day(today.as_of)}</span>
            )}
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="flex items-center gap-2 rounded-sm border border-line px-2.5 py-1 text-muted-foreground transition-colors hover:border-line-strong hover:text-foreground"
            >
              <Search className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">Search</span>
              <kbd className="hidden rounded-[3px] bg-panel-2 px-1 font-mono text-[11px] sm:inline">⌘K</kbd>
            </button>
            <button
              type="button"
              onClick={toggle}
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-sm p-1.5 text-muted-foreground transition-colors hover:text-foreground"
            >
              {theme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
            </button>
          </div>
        </div>
        {/* phones and tablets: pages as a scrolling strip instead of the rail */}
        <nav aria-label="Pages" className="flex gap-2 overflow-x-auto border-t border-line px-3 py-1 [scrollbar-width:none] md:hidden">
          {ALL_NAV.map((it) => (
            <NavLink
              key={it.to}
              to={it.to}
              className={({ isActive }) =>
                cn("inline-flex min-h-11 shrink-0 items-center rounded-sm px-3 text-[13.5px] text-muted-foreground", isActive && "bg-panel-2 text-foreground")
              }
            >
              {it.label}
            </NavLink>
          ))}
        </nav>
      </header>
      <div className="flex">
        {/* the side panel slides shut to give the page the full width; the width animates, the links keep their size */}
        <aside
          aria-hidden={!railOpen}
          inert={!railOpen}
          className={cn(
            "sticky top-12 hidden h-[calc(100dvh-3rem)] shrink-0 overflow-x-hidden overflow-y-auto border-line transition-[width,border-color] duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] motion-reduce:transition-none md:block",
            railOpen ? "w-56 border-r" : "w-0 border-r border-transparent",
          )}
        >
          <Rail
            onCollapse={() => setRailOpen(false)}
            className={cn("w-56 py-5 transition-opacity duration-200 motion-reduce:transition-none", railOpen ? "opacity-100" : "opacity-0")}
          />
        </aside>
        <button
          type="button"
          onClick={() => setRailOpen(true)}
          aria-label="Show the side panel"
          title="Show the side panel"
          tabIndex={railOpen ? -1 : 0}
          className={cn(
            "fixed left-2 top-[3.6rem] z-20 hidden size-8 place-items-center rounded-md border border-line bg-panel/90 text-muted-foreground backdrop-blur transition-[opacity,transform] duration-300 hover:text-foreground active:scale-95 motion-reduce:transition-none md:grid",
            railOpen ? "pointer-events-none -translate-x-2 opacity-0" : "translate-x-0 opacity-100",
          )}
        >
          <ChevronsRight className="size-4" aria-hidden />
        </button>
        <main id="main" className={cn("min-w-0 flex-1 px-4 py-6 transition-[padding] duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] motion-reduce:transition-none md:px-8 md:py-8", !railOpen && "md:pl-14")}>
          <Outlet />
        </main>
      </div>
      <CommandPalette open={paletteOpen} onOpenChange={setPaletteOpen} />
    </div>
  );
}
