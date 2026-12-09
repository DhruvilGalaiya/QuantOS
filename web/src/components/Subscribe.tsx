import { useId, useState, type FormEvent } from "react";
import { cn } from "@/lib/utils";

/**
 * Sign-up for the QuantOS Brief (Sunday 09:00 IST email). The address goes straight to the owner's Google Sheet
 * through a Google Apps Script web app (newsletter/apps-script/Code.gs); no confirmation step.
 * The URL is public by design: it only accepts an email address.
 */
const ENDPOINT =
  import.meta.env.VITE_NEWSLETTER_URL ??
  "https://script.google.com/macros/s/AKfycbxVgVe3zulsSqpgC9Ua8f2HvUUFGzfj7qY6e_P19AWhHsNt2ErLrQpKcGtYgua-_IUWMQ/exec";
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

type State = "idle" | "sending" | "done" | "error";

export function Subscribe({ source, className, tone = "landing" }: { source: string; className?: string; tone?: "landing" | "app" }) {
  const id = useId();
  const [email, setEmail] = useState("");
  const [trap, setTrap] = useState(""); // hidden from people; bots fill it in
  const [state, setState] = useState<State>("idle");
  const [error, setError] = useState("");

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const value = email.trim();
    if (!EMAIL_RE.test(value)) {
      setState("error");
      setError("That doesn't look like an email address. Check it and try again.");
      return;
    }
    setState("sending");
    try {
      // text/plain keeps this a simple request, so the browser sends it without a preflight check
      const res = await fetch(ENDPOINT, { method: "POST", headers: { "content-type": "text/plain;charset=utf-8" }, body: JSON.stringify({ email: value, website: trap, source }) });
      const data = (await res.json().catch(() => ({}))) as { ok?: boolean; error?: string };
      if (!data.ok) throw new Error(data.error === "invalid_email" ? "That doesn't look like an email address. Check it and try again." : "");
      setState("done");
    } catch (err) {
      setState("error");
      setError((err as Error).message || "Couldn't sign you up just now. Try again in a minute.");
    }
  };

  if (state === "done") {
    return (
      <p role="status" className={cn("text-[15px] text-foreground", className)}>
        You're in. The first QuantOS Brief arrives Sunday at 9:00 AM IST.
      </p>
    );
  }

  return (
    <form onSubmit={submit} noValidate className={cn("w-full max-w-md", className)}>
      <label htmlFor={id} className="sr-only">
        Email address
      </label>
      <div className="flex flex-col gap-2.5 sm:flex-row">
        <input
          id={id}
          type="email"
          inputMode="email"
          autoComplete="email"
          placeholder="you@example.com"
          value={email}
          onChange={(e) => {
            setEmail(e.target.value);
            if (state === "error") setState("idle");
          }}
          aria-invalid={state === "error" || undefined}
          aria-describedby={state === "error" ? `${id}-note` : undefined}
          className={cn(
            "min-h-11 flex-1 px-4 text-[16px] text-foreground outline-none transition-colors placeholder:text-faint",
            tone === "landing"
              ? "rounded-full border border-white/15 bg-white/[0.04] focus:border-[var(--accent-saffron)]"
              : "rounded-md border border-line bg-panel focus:border-[var(--accent-saffron)]",
          )}
        />
        <input type="text" name="website" tabIndex={-1} autoComplete="off" value={trap} onChange={(e) => setTrap(e.target.value)} className="hidden" aria-hidden />
        <button type="submit" disabled={state === "sending"} className={cn(tone === "landing" ? "btn-solid" : "btn-solid !min-h-11 !rounded-md !px-4 !text-[14px]", "disabled:opacity-60")}>
          {state === "sending" ? "Signing up…" : "Get the QuantOS Brief"}
        </button>
      </div>
      {state === "error" && (
        <p id={`${id}-note`} role="alert" className="mt-2.5 text-[13px] text-down">
          {error}
        </p>
      )}
    </form>
  );
}
