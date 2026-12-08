"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";

export type KbPlayer = {
  id: string;
  name: string;
  teamSlug: string;
  teamName: string;
  oppName: string;
  isHome: boolean;
  pos: string;
  inLastXI: boolean;
  safety: string;
  difficulty: string;
  kbProjected: number;
  kbFloor: number;
  kbCeiling: number;
  teamWinProb: number;
  gaP90: number;
  goalsP90: number;
  assistsP90: number;
  yellowP90: number;
  mins14d: number;
  ppg: number;
  tags: string[];
  verdict: string;
};

export type RootForPick = {
  category: string;
  badge: string;
  team: string;
  match: string;
  metric: string;
  reason: string;
};

export type KickbasePayload = {
  generatedAt: string;
  season: string;
  matchday: number;
  captains: KbPlayer[];
  differentials: KbPlayer[];
  rootFor: RootForPick[];
  players: KbPlayer[];
};

const POS_STYLE: Record<string, string> = {
  GK: "bg-amber-500/20 text-amber-300 border-amber-400/35",
  DEF: "bg-sky-500/20 text-sky-300 border-sky-400/35",
  MID: "bg-emerald-500/20 text-emerald-300 border-emerald-400/35",
  FWD: "bg-rose-500/20 text-rose-300 border-rose-400/35",
};

const DIFF_STYLE: Record<string, string> = {
  Green: "bg-emerald-500/15 text-emerald-300 border-emerald-400/30",
  Neutral: "bg-amber-500/15 text-amber-200 border-amber-400/30",
  Tough: "bg-rose-500/15 text-rose-300 border-rose-400/30",
};

const BADGE_STYLE: Record<string, string> = {
  BANK: "bg-emerald-500/20 text-emerald-300 border-emerald-400/40",
  "MUST-WATCH": "bg-amber-500/20 text-amber-200 border-amber-400/40",
  UNDERDOG: "bg-rose-500/20 text-rose-300 border-rose-400/40",
  SPICY: "bg-orange-500/20 text-orange-300 border-orange-400/40",
};

export function KickbaseClient({ data }: { data: KickbasePayload }) {
  const [posFilter, setPosFilter] = useState<string>("ALL");
  const [strat, setStrat] = useState<"all" | "locked" | "fresh" | "diff" | "green">("all");
  const [sortBy, setSortBy] = useState<"kbProjected" | "kbCeiling" | "kbFloor" | "gaP90">("kbProjected");
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return data.players
      .filter((p) => (posFilter === "ALL" ? true : p.pos === posFilter))
      .filter((p) => {
        if (strat === "locked") return p.safety === "Locked";
        if (strat === "fresh") return p.mins14d <= 90 && p.inLastXI;
        if (strat === "diff") return !p.inLastXI && p.kbCeiling >= 135;
        if (strat === "green") return p.difficulty === "Green";
        return true;
      })
      .filter((p) => (!q ? true : p.name.toLowerCase().includes(q) || p.teamName.toLowerCase().includes(q)))
      .sort((a, b) => b[sortBy] - a[sortBy])
      .slice(0, 60);
  }, [data.players, posFilter, strat, sortBy, query]);

  const maxCeiling = 260;

  return (
    <div className="mx-auto max-w-6xl px-5 py-10 space-y-10">
      {/* Header */}
      <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.22em] text-emerald-300">
            Bundesliga {data.season} · Matchday {data.matchday}
          </p>
          <h1 className="display mt-1 text-5xl md:text-7xl">KICKBASE SCOUT &amp; ROOT-FOR GUIDE</h1>
          <p className="mt-2 max-w-2xl text-sm text-muted">
            Matchday Kickbase projections combining team win &amp; clean-sheet probability, rolling
            G+A/90, 14-day fatigue rotation risk, and card penalties across {data.players.length}{" "}
            active Bundesliga players.
          </p>
        </div>
      </div>

      {/* Top 3 Captaincy Podium */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="display text-3xl">Top Matchday Captain Picks</h2>
          <span className="text-xs text-muted">Locked starters with highest projected raw + bonus pts</span>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          {data.captains.slice(0, 3).map((p, idx) => {
            const medal = idx === 0 ? "border-amber-400/50" : idx === 1 ? "border-white/25" : "border-orange-400/35";
            const rankLabel = idx === 0 ? "#1 CAPTAIN PICK" : idx === 1 ? "#2 VICE CAPTAIN" : "#3 SAFE ANCHOR";
            const floorPct = Math.min(100, (p.kbFloor / maxCeiling) * 100);
            const ceilPct = Math.min(100, (p.kbCeiling / maxCeiling) * 100);
            const projPct = Math.min(100, (p.kbProjected / maxCeiling) * 100);
            return (
              <div key={p.id} className={`glass card-hover rounded-2xl p-5 border ${medal} space-y-3`}>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold tracking-[0.18em] text-amber-300">{rankLabel}</span>
                  <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${POS_STYLE[p.pos] || ""}`}>
                    {p.pos}
                  </span>
                </div>
                <div>
                  <div className="text-xl font-semibold text-ink">{p.name}</div>
                  <div className="text-xs text-muted">
                    {p.teamName} {p.isHome ? "vs" : "@"} {p.oppName}
                  </div>
                </div>
                <div className="flex items-baseline justify-between pt-1">
                  <div>
                    <span className="display text-4xl text-emerald-300">{p.kbProjected.toFixed(0)}</span>
                    <span className="ml-1 text-xs text-muted">proj. pts</span>
                  </div>
                  <div className="text-right text-[11px] text-muted">
                    Floor <span className="text-ink font-medium">{p.kbFloor.toFixed(0)}</span> · Ceil{" "}
                    <span className="text-emerald-300 font-medium">{p.kbCeiling.toFixed(0)}</span>
                  </div>
                </div>
                {/* Floor-to-Ceiling visual bar */}
                <div className="relative h-2 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="absolute top-0 bottom-0 rounded-full bg-emerald-500/35"
                    style={{ left: `${floorPct}%`, width: `${Math.max(4, ceilPct - floorPct)}%` }}
                  />
                  <div
                    className="absolute top-0 bottom-0 w-1.5 rounded-full bg-emerald-300"
                    style={{ left: `${projPct}%` }}
                  />
                </div>
                <p className="text-[11px] text-muted leading-relaxed">{p.verdict}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Who to Root For Matchday Guide */}
      <section className="space-y-4">
        <h2 className="display text-3xl">Who to Root For This Weekend</h2>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {data.rootFor.map((r, i) => (
            <div key={i} className="glass card-hover rounded-2xl p-5 flex flex-col justify-between gap-3">
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] uppercase tracking-wider text-muted">{r.category}</span>
                  <span className={`rounded-full border px-2 py-0.5 text-[10px] font-bold ${BADGE_STYLE[r.badge] || ""}`}>
                    {r.badge}
                  </span>
                </div>
                <div className="text-lg font-semibold text-ink leading-snug">{r.team}</div>
                <div className="text-xs font-medium text-emerald-300">{r.metric}</div>
              </div>
              <p className="text-xs text-muted leading-relaxed">{r.reason}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Interactive Floor vs Ceiling Quadrant Chart */}
      <section className="glass rounded-2xl p-5 md:p-6 space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="display text-3xl">Floor vs. Ceiling Quadrant (Top 60 Players)</h2>
            <p className="text-xs text-muted">
              Top-right = Elite Captains (high floor + high ceiling) · Top-left = Boom-or-Bust Differentials
            </p>
          </div>
          <div className="flex flex-wrap gap-3 text-[11px]">
            <span className="inline-flex items-center gap-1.5 text-rose-300">
              <span className="h-2.5 w-2.5 rounded-full bg-[#fb7185]" /> FWD
            </span>
            <span className="inline-flex items-center gap-1.5 text-emerald-300">
              <span className="h-2.5 w-2.5 rounded-full bg-[#3ecf8e]" /> MID
            </span>
            <span className="inline-flex items-center gap-1.5 text-sky-300">
              <span className="h-2.5 w-2.5 rounded-full bg-[#6aa7e8]" /> DEF
            </span>
            <span className="inline-flex items-center gap-1.5 text-amber-300">
              <span className="h-2.5 w-2.5 rounded-full bg-[#fbbf24]" /> GK
            </span>
          </div>
        </div>
        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart margin={{ top: 12, right: 20, bottom: 20, left: 0 }}>
              <CartesianGrid stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="kbFloor"
                name="Safe Floor"
                tick={{ fill: "#9aab9a", fontSize: 11 }}
                label={{ value: "Safe Floor Points →", position: "bottom", fill: "#9aab9a", fontSize: 11 }}
              />
              <YAxis
                type="number"
                dataKey="kbCeiling"
                name="Ceiling Upside"
                tick={{ fill: "#9aab9a", fontSize: 11 }}
                label={{ value: "Ceiling Upside →", angle: -90, position: "insideLeft", fill: "#9aab9a", fontSize: 11 }}
              />
              <ZAxis type="number" dataKey="kbProjected" range={[45, 190]} />
              <ReferenceLine x={70} stroke="rgba(255,255,255,0.2)" strokeDasharray="4 4" />
              <ReferenceLine y={180} stroke="rgba(255,255,255,0.2)" strokeDasharray="4 4" />
              <Tooltip
                cursor={{ strokeDasharray: "3 3" }}
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null;
                  const p = payload[0].payload as KbPlayer;
                  return (
                    <div className="rounded-xl border border-white/15 bg-[#0d1912] p-3 text-xs shadow-xl">
                      <div className="font-semibold text-ink">
                        {p.name} <span className="text-muted">({p.pos})</span>
                      </div>
                      <div className="text-[11px] text-muted">
                        {p.teamName} {p.isHome ? "vs" : "@"} {p.oppName}
                      </div>
                      <div className="mt-1.5 text-emerald-300 font-semibold">
                        Proj: {p.kbProjected.toFixed(0)} pts · Floor {p.kbFloor.toFixed(0)} · Ceil {p.kbCeiling.toFixed(0)}
                      </div>
                    </div>
                  );
                }}
              />
              <Scatter name="FWD" data={data.players.slice(0, 60).filter((p) => p.pos === "FWD")} fill="#fb7185" fillOpacity={0.85} />
              <Scatter name="MID" data={data.players.slice(0, 60).filter((p) => p.pos === "MID")} fill="#3ecf8e" fillOpacity={0.85} />
              <Scatter name="DEF" data={data.players.slice(0, 60).filter((p) => p.pos === "DEF")} fill="#6aa7e8" fillOpacity={0.85} />
              <Scatter name="GK" data={data.players.slice(0, 60).filter((p) => p.pos === "GK")} fill="#fbbf24" fillOpacity={0.85} />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Interactive Player Explorer */}
      <section className="glass rounded-2xl p-5 md:p-6 space-y-5">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div>
            <h2 className="display text-3xl">Player Picker ({filtered.length} shown)</h2>
            <p className="text-xs text-muted">Filter by position, rotation safety, and upside ceiling</p>
          </div>
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search player or club..."
            className="w-full md:w-64 rounded-xl border border-white/15 bg-black/30 px-3.5 py-2 text-xs text-ink placeholder:text-muted focus:border-emerald-400/60 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5">
            {["ALL", "GK", "DEF", "MID", "FWD"].map((pos) => (
              <button
                key={pos}
                onClick={() => setPosFilter(pos)}
                className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                  posFilter === pos
                    ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                    : "border-white/10 text-muted hover:text-ink"
                }`}
              >
                {pos}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap gap-1.5">
            {[
              ["all", "All"],
              ["locked", "Locked Starters"],
              ["green", "Green Matchup"],
              ["fresh", "Fresh Legs"],
              ["diff", "Differentials"],
            ].map(([k, label]) => (
              <button
                key={k}
                onClick={() => setStrat(k as typeof strat)}
                className={`rounded-full border px-3 py-1 text-xs transition ${
                  strat === k
                    ? "border-white/40 bg-white/15 text-ink"
                    : "border-white/10 text-muted hover:text-ink"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as typeof sortBy)}
            className="rounded-xl border border-white/15 bg-black/40 px-3 py-1.5 text-xs text-ink"
          >
            <option value="kbProjected">Sort: Projected Pts</option>
            <option value="kbCeiling">Sort: Ceiling Upside</option>
            <option value="kbFloor">Sort: Safe Floor</option>
            <option value="gaP90">Sort: G+A / 90</option>
          </select>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-white/10 text-muted">
              <tr>
                <th className="py-2.5 pr-3">Player</th>
                <th className="py-2.5 pr-3">Matchup</th>
                <th className="py-2.5 pr-3">Safety</th>
                <th className="py-2.5 pr-3 text-right">Proj.</th>
                <th className="py-2.5 pr-3 text-right">Floor–Ceil</th>
                <th className="py-2.5 pr-3 text-right">G+A/90</th>
                <th className="py-2.5 pr-3 text-right">14d Min</th>
                <th className="py-2.5">Tags</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((p) => (
                <tr key={p.id} className="border-b border-white/5 hover:bg-white/[0.02]">
                  <td className="py-2.5 pr-3">
                    <div className="flex items-center gap-2">
                      <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${POS_STYLE[p.pos] || ""}`}>
                        {p.pos}
                      </span>
                      <div>
                        <div className="font-medium text-ink">{p.name}</div>
                        <div className="text-[11px] text-muted">{p.teamName}</div>
                      </div>
                    </div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <span className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${DIFF_STYLE[p.difficulty] || ""}`}>
                      {p.isHome ? "H" : "A"} vs {p.oppName}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 text-muted">{p.safety}</td>
                  <td className="py-2.5 pr-3 text-right font-semibold text-emerald-300 text-sm">
                    {p.kbProjected.toFixed(0)}
                  </td>
                  <td className="py-2.5 pr-3 text-right text-muted">
                    {p.kbFloor.toFixed(0)}–<span className="text-ink">{p.kbCeiling.toFixed(0)}</span>
                  </td>
                  <td className="py-2.5 pr-3 text-right">{p.gaP90.toFixed(2)}</td>
                  <td className="py-2.5 pr-3 text-right text-muted">{p.mins14d}m</td>
                  <td className="py-2.5">
                    <div className="flex flex-wrap gap-1">
                      {p.tags.map((t) => (
                        <span key={t} className="rounded bg-white/10 px-1.5 py-0.5 text-[10px] text-ink">
                          {t}
                        </span>
                      ))}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
