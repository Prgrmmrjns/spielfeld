import fs from "node:fs";
import path from "node:path";
import Link from "next/link";
import { MatchRow } from "@/components/MatchRow";
import { getForecasts, getMetrics, pct } from "@/lib/data";

export const dynamic = "force-static";

function readPublicJson<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(path.join(process.cwd(), "public", "data", file), "utf-8")) as T;
  } catch {
    return null;
  }
}

export default async function HomePage() {
  const [forecasts, metrics] = await Promise.all([getForecasts(), getMetrics()]);
  const overall = (metrics.overall || {}) as Record<string, { log_loss?: number; accuracy?: number }>;
  const slate = forecasts.matches.filter((m) => m.is_current_matchday);
  const shown = slate.length ? slate : forecasts.matches.slice(0, 9);

  const kb = readPublicJson<{
    captains?: { name: string; teamName: string; kbProjected: number; oppName: string }[];
    rootFor?: { category: string; badge: string; team: string; match: string; metric: string; reason: string }[];
  }>("kickbase_scout.json");
  const autopsy = readPublicJson<{
    nMatchesAnalyzed?: number;
    mythBusters?: { metric: string; winRate: number }[];
  }>("match_autopsy.json");

  const topCaptain = kb?.captains?.[0];
  const mustWatch = kb?.rootFor?.find((r) => r.badge === "MUST-WATCH") ?? kb?.rootFor?.[0];
  const upset = kb?.rootFor?.find((r) => r.badge === "UNDERDOG");
  const topMyth = autopsy?.mythBusters?.[0];

  return (
    <div>
      <section className="relative overflow-hidden">
        <div className="pitch-grid absolute inset-0 opacity-45" />
        <div className="relative mx-auto max-w-6xl px-5 pb-12 pt-14 md:pt-20">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs uppercase tracking-[0.2em] text-emerald-300">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
            Bundesliga {forecasts.season_year}/{String(forecasts.season_year + 1).slice(2)} · MD{" "}
            {forecasts.current_matchday ?? "—"}
          </div>
          <h1 className="display rise rise-delay-1 mt-4 max-w-4xl text-6xl leading-[0.92] md:text-8xl">
            BUNDESLIGA INTELLIGENCE &amp; KICKBASE LAB
          </h1>
          <p className="rise rise-delay-2 mt-4 max-w-2xl text-base md:text-lg text-muted">
            15,325-match multi-league probabilities, interactive Starting-XI chemistry &amp; PvP
            duels, Kickbase captaincy projections, and post-match tactical autopsies.
          </p>

          <div className="rise rise-delay-3 mt-7 flex flex-wrap items-center gap-3">
            <Link
              href="/kickbase"
              className="rounded-full bg-emerald-500 px-5 py-2.5 text-sm font-semibold text-[#08130d] transition hover:bg-emerald-400"
            >
              Open Kickbase Scout →
            </Link>
            <Link
              href="/xi-lab"
              className="rounded-full border border-white/20 bg-white/5 px-5 py-2.5 text-sm font-medium text-ink transition hover:bg-white/10"
            >
              Simulate Best XI
            </Link>
            <Link
              href="/why-they-won"
              className="rounded-full border border-white/15 px-5 py-2.5 text-sm text-muted transition hover:text-ink hover:border-white/30"
            >
              Why Teams Won
            </Link>
          </div>

          <div className="rise rise-delay-3 mt-10 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {topCaptain && (
              <Link href="/kickbase" className="glass card-hover rounded-2xl p-4 block">
                <div className="text-[11px] uppercase tracking-wider text-emerald-300">
                  Top Kickbase Captain
                </div>
                <div className="mt-1.5 text-xl font-semibold text-ink">{topCaptain.name}</div>
                <div className="mt-0.5 text-xs text-muted">
                  {topCaptain.teamName} vs {topCaptain.oppName}
                </div>
                <div className="mt-2.5 inline-block rounded-lg bg-emerald-500/15 px-2.5 py-1 text-xs font-semibold text-emerald-300">
                  {topCaptain.kbProjected.toFixed(0)} proj. pts
                </div>
              </Link>
            )}
            {mustWatch && (
              <Link href="/xi-lab" className="glass card-hover rounded-2xl p-4 block">
                <div className="text-[11px] uppercase tracking-wider text-amber-300">
                  {mustWatch.category}
                </div>
                <div className="mt-1.5 text-base font-semibold text-ink leading-snug">
                  {mustWatch.team}
                </div>
                <div className="mt-2 inline-block rounded-lg bg-amber-500/15 px-2.5 py-1 text-xs font-medium text-amber-200">
                  {mustWatch.metric}
                </div>
              </Link>
            )}
            {upset && (
              <Link href="/kickbase" className="glass card-hover rounded-2xl p-4 block">
                <div className="text-[11px] uppercase tracking-wider text-rose-300">
                  Upset Radar
                </div>
                <div className="mt-1.5 text-xl font-semibold text-ink">{upset.team}</div>
                <div className="mt-0.5 text-xs text-muted">{upset.match}</div>
                <div className="mt-2 inline-block rounded-lg bg-rose-500/15 px-2.5 py-1 text-xs font-semibold text-rose-300">
                  {upset.metric}
                </div>
              </Link>
            )}
            {topMyth && (
              <Link href="/why-they-won" className="glass card-hover rounded-2xl p-4 block">
                <div className="text-[11px] uppercase tracking-wider text-sky-300">
                  What Wins Games ({autopsy?.nMatchesAnalyzed} matches)
                </div>
                <div className="mt-1.5 text-lg font-semibold text-ink">{topMyth.metric}</div>
                <div className="mt-2 inline-block rounded-lg bg-sky-500/15 px-2.5 py-1 text-xs font-semibold text-sky-300">
                  Wins {topMyth.winRate}% of matches →
                </div>
              </Link>
            )}
          </div>

          <div className="mt-7 flex flex-wrap gap-8 border-t border-white/10 pt-5 text-xs text-muted">
            <div>
              <span className="display text-2xl text-ink mr-2">
                {overall.model?.log_loss != null ? overall.model.log_loss.toFixed(3) : "—"}
              </span>
              OOF log loss
            </div>
            <div>
              <span className="display text-2xl text-ink mr-2">
                {overall.model?.accuracy != null ? pct(overall.model.accuracy) : "—"}
              </span>
              OOF accuracy
            </div>
            <div>
              <span className="display text-2xl text-ink mr-2">15,325</span>
              European training matches
            </div>
          </div>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-5 pb-24">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="display text-4xl">Upcoming matchday</h2>
            <p className="mt-1 text-sm text-muted">
              Tap any fixture for win drivers, bookmaker comparison, and player what-ifs.
            </p>
          </div>
          <Link href="/xi-lab" className="text-xs font-medium text-emerald-300 hover:underline">
            Customize starting XIs in XI Lab →
          </Link>
        </div>
        <div className="grid gap-4 md:grid-cols-2">
          {shown.map((m, i) => (
            <MatchRow key={m.match_uid} match={m} index={i} />
          ))}
        </div>
      </section>
    </div>
  );
}
