"use client";

import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type MythBuster = { metric: string; winRate: number; n: number };

type MatchStat = { label: string; home: number; away: number };
type RadarPoint = { axis: string; home: number; away: number };

type Motm = {
  name: string;
  team: string;
  pos: string;
  goals: number;
  assists: number;
  sot: number;
  saves: number;
  minutes: number;
} | null;

type MatchAutopsy = {
  matchId: string;
  season: number;
  matchday: number | null;
  kickoff: string;
  homeSlug: string;
  awaySlug: string;
  homeName: string;
  awayName: string;
  homeGoals: number;
  awayGoals: number;
  result: string;
  winner: string;
  archetype: string;
  reasons: string[];
  motm: Motm;
  referee: string | null;
  formations: string;
  stats: MatchStat[];
  radar: RadarPoint[];
};

export type AutopsyPayload = {
  generatedAt: string;
  nMatchesAnalyzed: number;
  mythBusters: MythBuster[];
  recentMatches: MatchAutopsy[];
};

const ARCHETYPE_COLOR: Record<string, string> = {
  "Total Domination": "bg-emerald-500/20 text-emerald-300 border-emerald-400/40",
  "Clinical Counter-Punch": "bg-amber-500/20 text-amber-200 border-amber-400/40",
  "Smash & Grab": "bg-rose-500/20 text-rose-300 border-rose-400/40",
  "Goalkeeper Masterclass": "bg-sky-500/20 text-sky-300 border-sky-400/40",
  "High-Octane Thriller": "bg-orange-500/20 text-orange-300 border-orange-400/40",
  "Controlled Execution": "bg-teal-500/20 text-teal-200 border-teal-400/40",
};

export function WhyTheyWonClient({ data }: { data: AutopsyPayload }) {
  const [teamFilter, setTeamFilter] = useState<string>("ALL");
  const [selectedId, setSelectedId] = useState<string>(data.recentMatches[0]?.matchId ?? "");

  const teamOptions = useMemo(() => {
    const set = new Set<string>();
    data.recentMatches.forEach((m) => {
      set.add(m.homeName);
      set.add(m.awayName);
    });
    return ["ALL", ...Array.from(set).sort()];
  }, [data.recentMatches]);

  const visibleMatches = useMemo(() => {
    if (teamFilter === "ALL") return data.recentMatches;
    return data.recentMatches.filter((m) => m.homeName === teamFilter || m.awayName === teamFilter);
  }, [data.recentMatches, teamFilter]);

  const active =
    visibleMatches.find((m) => m.matchId === selectedId) ?? visibleMatches[0] ?? data.recentMatches[0];

  return (
    <div className="mx-auto max-w-6xl px-5 py-10 space-y-10">
      {/* Header */}
      <div>
        <p className="text-xs uppercase tracking-[0.22em] text-sky-300">
          Post-Match Tactical DNA · {data.nMatchesAnalyzed.toLocaleString()} Bundesliga Matches Analyzed
        </p>
        <h1 className="display mt-1 text-5xl md:text-7xl">WHY THEY WON</h1>
        <p className="mt-2 max-w-2xl text-sm text-muted">
          Deconstructing Bundesliga results from 28 ESPN boxscore stats per team: which metrics
          actually win matches, tactical win archetypes, radar DNA, and Man of the Match impact.
        </p>
      </div>

      {/* Season-Wide Myth-Busters Chart */}
      <section className="glass rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="display text-3xl">What Actually Wins Bundesliga Matches?</h2>
            <p className="text-xs text-muted">
              Empirical win rate when a team outperforms its opponent in each stat (excluding draws &amp; ties, N={data.nMatchesAnalyzed})
            </p>
          </div>
          <span className="rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-300">
            Shots on Target beats Possession by far
          </span>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={data.mythBusters}
              layout="vertical"
              margin={{ top: 4, right: 28, left: 20, bottom: 4 }}
            >
              <XAxis
                type="number"
                domain={[0, 100]}
                tick={{ fill: "#9aab9a", fontSize: 11 }}
                tickFormatter={(v) => `${v}%`}
              />
              <YAxis
                type="category"
                dataKey="metric"
                width={155}
                tick={{ fill: "#eef2e6", fontSize: 12 }}
              />
              <Tooltip
                cursor={{ fill: "rgba(255,255,255,0.04)" }}
                contentStyle={{
                  background: "#0f1c15",
                  border: "1px solid rgba(255,255,255,0.15)",
                  borderRadius: "12px",
                  fontSize: "12px",
                }}
                formatter={(val) => [`${val}% win rate`, "When leading"]}
              />
              <Bar dataKey="winRate" fill="#3ecf8e" radius={[0, 8, 8, 0]} barSize={20} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Match Selector */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="display text-3xl">Recent Match Autopsies</h2>
          <select
            value={teamFilter}
            onChange={(e) => {
              setTeamFilter(e.target.value);
              setSelectedId("");
            }}
            className="rounded-xl border border-white/15 bg-black/40 px-3.5 py-2 text-xs text-ink"
          >
            {teamOptions.map((t) => (
              <option key={t} value={t}>
                {t === "ALL" ? "All Bundesliga Clubs" : t}
              </option>
            ))}
          </select>
        </div>

        <div className="flex gap-2 overflow-x-auto pb-2">
          {visibleMatches.map((m) => {
            const isSel = m.matchId === active.matchId;
            return (
              <button
                key={m.matchId}
                onClick={() => setSelectedId(m.matchId)}
                className={`shrink-0 rounded-xl border px-3.5 py-2 text-left text-xs transition ${
                  isSel
                    ? "border-emerald-400/60 bg-emerald-500/15 text-ink"
                    : "border-white/10 bg-white/[0.02] text-muted hover:border-white/25 hover:text-ink"
                }`}
              >
                <div className="font-semibold">
                  {m.homeName} {m.homeGoals}–{m.awayGoals} {m.awayName}
                </div>
                <div className="mt-0.5 text-[10px] opacity-75">
                  {m.kickoff} · {m.archetype}
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Active Match Deep Autopsy */}
      {active && (
        <section className="space-y-6">
          {/* Scoreboard + Archetype + Reasons */}
          <div className="glass rounded-2xl p-6 space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full border px-3 py-1 text-[11px] font-semibold ${
                      ARCHETYPE_COLOR[active.archetype] || "border-white/20 bg-white/10 text-ink"
                    }`}
                  >
                    {active.archetype}
                  </span>
                  <span className="text-xs text-muted">
                    {active.kickoff} {active.matchday ? `· MD ${active.matchday}` : ""} · {active.formations}
                  </span>
                </div>
                <h3 className="display mt-3 text-4xl md:text-5xl">
                  <span className="text-home">{active.homeName}</span>{" "}
                  <span className="mx-2 text-ink">
                    {active.homeGoals} – {active.awayGoals}
                  </span>{" "}
                  <span className="text-away">{active.awayName}</span>
                </h3>
              </div>

              {active.motm && (
                <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 px-4 py-3 text-right">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-amber-300">
                    Man of the Match
                  </div>
                  <div className="mt-0.5 text-base font-semibold text-ink">{active.motm.name}</div>
                  <div className="text-[11px] text-muted">
                    {active.motm.team} · {active.motm.goals}G {active.motm.assists}A
                    {active.motm.saves > 0 ? ` · ${active.motm.saves} saves` : ` · ${active.motm.sot} SoT`}
                  </div>
                </div>
              )}
            </div>

            {/* Top 3 Quantitative Reasons */}
            <div className="grid gap-3 md:grid-cols-3">
              {active.reasons.map((r, i) => (
                <div key={i} className="rounded-xl border border-white/10 bg-white/[0.03] p-4">
                  <div className="text-[10px] font-bold uppercase tracking-wider text-emerald-300">
                    Key Driver #{i + 1}
                  </div>
                  <p className="mt-1.5 text-xs text-ink leading-relaxed">{r}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Radar Chart + Tug-of-War Stat Bars */}
          <div className="grid gap-6 lg:grid-cols-2">
            <div className="glass rounded-2xl p-6">
              <h4 className="display text-2xl">6-Axis Tactical DNA Radar</h4>
              <p className="text-xs text-muted">
                <span className="text-home font-medium">{active.homeName}</span> vs{" "}
                <span className="text-away font-medium">{active.awayName}</span>
              </p>
              <div className="mt-4 h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={active.radar} outerRadius="74%">
                    <PolarGrid stroke="rgba(255,255,255,0.12)" />
                    <PolarAngleAxis dataKey="axis" tick={{ fill: "#eef2e6", fontSize: 11 }} />
                    <Radar
                      name={active.homeName}
                      dataKey="home"
                      stroke="#3ecf8e"
                      fill="#3ecf8e"
                      fillOpacity={0.28}
                    />
                    <Radar
                      name={active.awayName}
                      dataKey="away"
                      stroke="#6aa7e8"
                      fill="#6aa7e8"
                      fillOpacity={0.25}
                    />
                    <Tooltip
                      contentStyle={{
                        background: "#0f1c15",
                        border: "1px solid rgba(255,255,255,0.15)",
                        borderRadius: "10px",
                        fontSize: "12px",
                      }}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass rounded-2xl p-6 space-y-4">
              <h4 className="display text-2xl">Match Stat Tug-of-War</h4>
              <div className="space-y-3">
                {active.stats.map((st) => {
                  const tot = st.home + st.away || 1;
                  const hPct = (st.home / tot) * 100;
                  const aPct = (st.away / tot) * 100;
                  return (
                    <div key={st.label} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className={st.home >= st.away ? "font-semibold text-home" : "text-muted"}>
                          {st.home}
                        </span>
                        <span className="text-muted">{st.label}</span>
                        <span className={st.away >= st.home ? "font-semibold text-away" : "text-muted"}>
                          {st.away}
                        </span>
                      </div>
                      <div className="flex h-2 overflow-hidden rounded-full bg-white/10 gap-0.5">
                        <div className="bg-[#3ecf8e]" style={{ width: `${hPct}%` }} />
                        <div className="bg-[#6aa7e8]" style={{ width: `${aPct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
