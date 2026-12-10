// QuantOS scheduler: a Cloudflare Worker whose timer ticks every minute and starts the GitHub data workflow
// on time (GitHub's own timer often starts runs hours late). GitHub still does all the work. The only secret
// is GH_TOKEN: a fine-grained token limited to starting workflows on the QuantOS repo.
import { dueSlots, type Slot, startOfLocalDay } from "./schedule.ts";

interface Env {
  GH_TOKEN: string;
  REPO: string;       // owner/name
  WORKFLOW: string;   // workflow file name
}

interface Run {
  display_title: string;
  status: string;
  conclusion: string | null;
  created_at: string;
}

const gh = (env: Env, path: string, init: RequestInit = {}) =>
  fetch(`https://api.github.com/repos/${env.REPO}${path}`, {
    ...init,
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: `Bearer ${env.GH_TOKEN}`,
      "User-Agent": "quantos-scheduler",
      "X-GitHub-Api-Version": "2022-11-28",
      ...(init.body ? { "Content-Type": "application/json" } : {}),
    },
  });

async function runsSince(env: Env, since: string): Promise<Run[]> {
  const r = await gh(env, `/actions/workflows/${env.WORKFLOW}/runs?event=workflow_dispatch&per_page=50&created=>=${since}`);
  if (!r.ok) throw new Error(`listing runs: HTTP ${r.status}`);
  return ((await r.json()) as { workflow_runs: Run[] }).workflow_runs;
}

async function handle(slot: Slot, now: Date, env: Env): Promise<string> {
  const today = await runsSince(env, startOfLocalDay(now, slot.market));
  const label = (r: Run) => r.display_title.split(" (")[0];
  // already started for this slot (a repeated tick inside the window)
  const recent = new Date(now.getTime() - 10 * 60_000).toISOString();
  if (today.some((r) => label(r) === slot.mode && r.display_title.includes(`(${slot.jobs})`) && r.created_at >= recent))
    return `${slot.mode} ${slot.at}: already started`;
  if (slot.after && today.some((r) => label(r) === slot.after && r.conclusion === "success"))
    return `${slot.mode} ${slot.at}: not needed, ${slot.after} succeeded`;
  const r = await gh(env, `/actions/workflows/${env.WORKFLOW}/dispatches`, {
    method: "POST",
    body: JSON.stringify({ ref: "main", inputs: { mode: slot.mode, jobs: slot.jobs } }),
  });
  if (!r.ok) throw new Error(`starting ${slot.mode}: HTTP ${r.status} ${await r.text()}`);
  return `${slot.mode} ${slot.at}: started (${slot.jobs})`;
}

export default {
  async scheduled(controller: ScheduledController, env: Env): Promise<void> {
    const now = new Date(controller.scheduledTime);
    const due = dueSlots(now);
    if (!due.length) return;
    if (!env.GH_TOKEN) {
      console.error("GH_TOKEN is not set: run `npx wrangler secret put GH_TOKEN`");
      return;
    }
    for (const slot of due) {
      try {
        console.log(await handle(slot, now, env));
      } catch (e) {
        console.error(String(e));
      }
    }
  },
} satisfies ExportedHandler<Env>;
