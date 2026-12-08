"use client";

import { useMemo, useState } from "react";
import { TacticalPitch } from "@/components/TacticalPitch";

function ClientProbBar({ home, draw, away }: { home: number; draw: number; away: number }) {
  const h = `${Math.max(home, 0.02) * 100}%`;
  const d = `${Math.max(draw, 0.02) * 100}%`;
  const a = `${Math.max(away, 0.02) * 100}%`;
  const fmt = (x: number) => `${(x * 100).toFixed(1)}%`;
  return (
    <div className="space-y-2">
      <div className="prob-bar" style={{ ["--h" as string]: h, ["--d" as string]: d, ["--a" as string]: a }}>
        <span />
        <span />
        <span />
      </div>
      <div className="flex justify-between text-xs tracking-wide text-muted">
        <span className="text-home">Home {fmt(home)}</span>
        <span className="text-draw">Draw {fmt(draw)}</span>
        <span className="text-away">Away {fmt(away)}</span>
      </div>
    </div>
  );
}

type Player = {
  id: string;
  name: string;
  pos: string;
  inLastXI: boolean;
  recentMins: number;
  careerMins: number;
  mins14d: number;
  goalsP90: number;
  assistsP90: number;
  gaP90: number;
  yellowP90: number;
  ppg: number;
};

type Duo = {
  p1: string;
  p2: string;
  p1Name: string;
  p2Name: string;
  games: number;
  ppg: number;
  gd: number;
};

type TeamData = {
  slug: string;
  name: string;
  elo: number;
  coach: string | null;
  formation: string;
  defaultXI: string[];
  squad: Player[];
  topDuos: Duo[];
};

type Pred = {
  prob_home: number;
  prob_draw: number;
  prob_away: number;
  xpts_home: number;
  xpts_away: number;
  highlights: {
    elo_diff: number;
    xi_ga_p90_diff: number;
    xi_chem_ppg_home: number;
    xi_chem_ppg_away: number;
    xi_pvp_win_rate_home: number;
    xi_pvp_known_pairs: number;
    xi_mins_14d_home: number;
    xi_mins_14d_away: number;
    match_card_chaos_index: number;
  };
};

type Swap = { out: string; in: string; delta_xpts: number };

type PvPDuel = {
  homePlayer: string;
  awayPlayer: string;
  games: number;
  homeWinRate: number;
  homeGdAvg: number;
};

type Fixture = {
  matchId: string;
  matchday: number;
  kickoff: string;
  homeSlug: string;
  awaySlug: string;
  homeName: string;
  awayName: string;
  baseline: Pred;
  bestXIHome: { optimizedXI: string[]; deltaXpts: number; swaps: Swap[]; pred: Pred };
  bestXIAway: { optimizedXI: string[]; deltaXpts: number; swaps: Swap[]; pred: Pred };
  pvpDuels: PvPDuel[];
};

export type XiLabPayload = {
  generatedAt: string;
  season: string;
  matchday: number;
  fixtures: Fixture[];
  teams: Record<string, TeamData>;
};

export type ModelZooPayload = {
  nTotalMatches: number;
  nBundesligaOOF: number;
  models: Record<string, { log_loss: number; brier: number; accuracy: number; n?: number }>;
} | null;

const POS_BADGE: Record<string, string> = {
  GK: "bg-amber-500/20 text-amber-300 border-amber-500/30",
  DEF: "bg-sky-500/20 text-sky-300 border-sky-500/30",
  MID: "bg-emerald-500/20 text-emerald-300 border-emerald-500/30",
  FWD: "bg-rose-500/20 text-rose-300 border-rose-500/30",
};

export function XiLabClient({
  data,
  zoo,
}: {
  data: XiLabPayload;
  zoo: ModelZooPayload;
}) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [mode, setMode] = useState<"baseline" | "bestHome" | "bestAway" | "custom">("baseline");

  const fixture = data.fixtures[selectedIdx] ?? data.fixtures[0];
  const homeTeam = data.teams[fixture.homeSlug];
  const awayTeam = data.teams[fixture.awaySlug];

  const [customHomeIds, setCustomHomeIds] = useState<string[]>(homeTeam?.defaultXI ?? []);
  const [customAwayIds, setCustomAwayIds] = useState<string[]>(awayTeam?.defaultXI ?? []);

  function selectFixture(idx: number) {
    setSelectedIdx(idx);
    setMode("baseline");
    const fx = data.fixtures[idx];
    setCustomHomeIds(data.teams[fx.homeSlug]?.defaultXI ?? []);
    setCustomAwayIds(data.teams[fx.awaySlug]?.defaultXI ?? []);
  }

  function togglePlayer(side: "home" | "away", pid: string) {
    setMode("custom");
    const setter = side === "home" ? setCustomHomeIds : setCustomAwayIds;
    setter((prev) => {
      if (prev.includes(pid)) {
        return prev.filter((id) => id !== pid);
      }
      if (prev.length >= 11) {
        return [...prev.slice(0, 10), pid];
      }
      return [...prev, pid];
    });
  }

  // Live probability & chemistry estimator for custom XI swaps anchored on exact LightGBM baseline
  const activePred = useMemo(() => {
    if (mode === "baseline") return fixture.baseline;
    if (mode === "bestHome") return fixture.bestXIHome.pred;
    if (mode === "bestAway") return fixture.bestXIAway.pred;

    const base = fixture.baseline;
    const hMap = new Map(homeTeam.squad.map((p) => [p.id, p]));
    const aMap = new Map(awayTeam.squad.map((p) => [p.id, p]));

    const sumStat = (ids: string[], map: Map<string, Player>, key: keyof Player) =>
      ids.reduce((acc, id) => acc + Number(map.get(id)?.[key] ?? 0), 0);

    const baseHGa = sumStat(homeTeam.defaultXI, hMap, "gaP90");
    const curHGa = sumStat(customHomeIds, hMap, "gaP90");
    const baseAGa = sumStat(awayTeam.defaultXI, aMap, "gaP90");
    const curAGa = sumStat(customAwayIds, aMap, "gaP90");

    const baseHPpg = sumStat(homeTeam.defaultXI, hMap, "ppg") / Math.max(homeTeam.defaultXI.length, 1);
    const curHPpg = sumStat(customHomeIds, hMap, "ppg") / Math.max(customHomeIds.length, 1);
    const baseAPpg = sumStat(awayTeam.defaultXI, aMap, "ppg") / Math.max(awayTeam.defaultXI.length, 1);
    const curAPpg = sumStat(customAwayIds, aMap, "ppg") / Math.max(customAwayIds.length, 1);

    const curHMins14 = sumStat(customHomeIds, hMap, "mins14d");
    const curAMins14 = sumStat(customAwayIds, aMap, "mins14d");

    // Shift log-odds smoothly based on G+A/90, player PPG, and fatigue deltas
    const deltaStrength =
      0.38 * ((curHGa - baseHGa) - (curAGa - baseAGa)) +
      0.75 * ((curHPpg - baseHPpg) - (curAPpg - baseAPpg)) -
      0.00025 * ((curHMins14 - base.highlights.xi_mins_14d_home) - (curAMins14 - base.highlights.xi_mins_14d_away));

    const lH = Math.log(Math.max(base.prob_home, 0.01)) + deltaStrength;
    const lD = Math.log(Math.max(base.prob_draw, 0.01));
    const lA = Math.log(Math.max(base.prob_away, 0.01)) - deltaStrength;
    const m = Math.max(lH, lD, lA);
    const eH = Math.exp(lH - m), eD = Math.exp(lD - m), eA = Math.exp(lA - m);
    const tot = eH + eD + eA;
    const pH = eH / tot, pD = eD / tot, pA = eA / tot;

    return {
      prob_home: pH,
      prob_draw: pD,
      prob_away: pA,
      xpts_home: 3 * pH + pD,
      xpts_away: 3 * pA + pD,
      highlights: {
        ...base.highlights,
        xi_ga_p90_diff: Number((curHGa - curAGa).toFixed(3)),
        xi_mins_14d_home: Math.round(curHMins14),
        xi_mins_14d_away: Math.round(curAMins14),
      },
    };
  }, [mode, fixture, homeTeam, awayTeam, customHomeIds, customAwayIds]);

  const activeHomeNames = useMemo(() => {
    if (mode === "bestHome") return new Set(fixture.bestXIHome.optimizedXI);
    if (mode === "custom") return new Set(customHomeIds);
    return new Set(homeTeam.defaultXI);
  }, [mode, fixture, homeTeam, customHomeIds]);

  const activeAwayNames = useMemo(() => {
    if (mode === "bestAway") return new Set(fixture.bestXIAway.optimizedXI);
    if (mode === "custom") return new Set(customAwayIds);
    return new Set(awayTeam.defaultXI);
  }, [mode, fixture, awayTeam, customAwayIds]);

  const deltaXptsHome = activePred.xpts_home - fixture.baseline.xpts_home;

  return (
    <div className="mx-auto max-w-6xl px-5 py-10 space-y-8">
      <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.2em] text-accent">
            Bundesliga {data.season} · Matchday {data.matchday}
          </p>
          <h1 className="display mt-1 text-5xl md:text-6xl">XI Lab</h1>
          <p className="mt-2 max-w-2xl text-sm text-muted">
            Hypothetical lineup simulator powered by 166 pre-match features: teammate chemistry
            matrices, player-vs-player nemesis duels, 14-day fatigue, and LightGBM Best-XI search.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => setMode("baseline")}
            className={`rounded-full px-4 py-2 text-xs font-medium transition border ${
              mode === "baseline"
                ? "border-white/40 bg-white/15 text-ink"
                : "border-white/10 text-muted hover:text-ink"
            }`}
          >
            Last Match XI
          </button>
          <button
            onClick={() => setMode("bestHome")}
            className={`rounded-full px-4 py-2 text-xs font-medium transition border ${
              mode === "bestHome"
                ? "border-emerald-400/60 bg-emerald-500/20 text-emerald-200"
                : "border-white/10 text-muted hover:text-ink"
            }`}
          >
            Optimize {fixture.homeName.split(" ")[0]} XI (+{fixture.bestXIHome.deltaXpts.toFixed(2)} xPts)
          </button>
          <button
            onClick={() => setMode("bestAway")}
            className={`rounded-full px-4 py-2 text-xs font-medium transition border ${
              mode === "bestAway"
                ? "border-sky-400/60 bg-sky-500/20 text-sky-200"
                : "border-white/10 text-muted hover:text-ink"
            }`}
          >
            Optimize {fixture.awayName.split(" ")[0]} XI (+{fixture.bestXIAway.deltaXpts.toFixed(2)} xPts)
          </button>
        </div>
      </div>

      {/* Fixture selector */}
      <div className="flex gap-2 overflow-x-auto pb-2">
        {data.fixtures.map((fx, i) => (
          <button
            key={fx.matchId}
            onClick={() => selectFixture(i)}
            className={`shrink-0 rounded-xl border px-3.5 py-2 text-left text-xs transition ${
              i === selectedIdx
                ? "border-accent/60 bg-accent/15 text-ink"
                : "border-white/10 bg-white/[0.02] text-muted hover:border-white/25 hover:text-ink"
            }`}
          >
            <div className="font-medium">
              {fx.homeName} vs {fx.awayName}
            </div>
            <div className="mt-0.5 text-[11px] opacity-75">
              H {(fx.baseline.prob_home * 100).toFixed(0)}% · D {(fx.baseline.prob_draw * 100).toFixed(0)}% · A{" "}
              {(fx.baseline.prob_away * 100).toFixed(0)}%
            </div>
          </button>
        ))}
      </div>

      {/* Live Match Probability & Key Signals */}
      <div className="glass rounded-2xl p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="display text-3xl">
              {fixture.homeName} <span className="text-muted">vs</span> {fixture.awayName}
            </h2>
            <p className="mt-1 text-xs text-muted">
              Elo diff: {activePred.highlights.elo_diff > 0 ? "+" : ""}
              {activePred.highlights.elo_diff} · Form: {homeTeam.formation} vs {awayTeam.formation} · Card Chaos:{" "}
              {activePred.highlights.match_card_chaos_index}
            </p>
          </div>
          <div className="flex gap-4 text-right">
            <div>
              <div className="text-[11px] uppercase tracking-wider text-muted">Home xPts</div>
              <div className="text-2xl font-semibold text-ink">
                {activePred.xpts_home.toFixed(2)}
                {Math.abs(deltaXptsHome) > 0.005 && (
                  <span className={`ml-1.5 text-xs ${deltaXptsHome > 0 ? "text-emerald-400" : "text-rose-400"}`}>
                    ({deltaXptsHome > 0 ? "+" : ""}
                    {deltaXptsHome.toFixed(2)})
                  </span>
                )}
              </div>
            </div>
            <div>
              <div className="text-[11px] uppercase tracking-wider text-muted">Away xPts</div>
              <div className="text-2xl font-semibold text-ink">{activePred.xpts_away.toFixed(2)}</div>
            </div>
          </div>
        </div>

        <ClientProbBar home={activePred.prob_home} draw={activePred.prob_draw} away={activePred.prob_away} />

        <div className="grid grid-cols-2 gap-3 pt-2 md:grid-cols-4">
          <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="text-[11px] text-muted">XI Attacking Diff (G+A/90)</div>
            <div className="mt-1 text-lg font-semibold">
              {activePred.highlights.xi_ga_p90_diff > 0 ? "+" : ""}
              {activePred.highlights.xi_ga_p90_diff.toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="text-[11px] text-muted">Teammate Chemistry PPG</div>
            <div className="mt-1 text-lg font-semibold">
              {activePred.highlights.xi_chem_ppg_home.toFixed(2)} vs {activePred.highlights.xi_chem_ppg_away.toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="text-[11px] text-muted">PvP Duel Edge ({activePred.highlights.xi_pvp_known_pairs} pairs)</div>
            <div className="mt-1 text-lg font-semibold">
              {(activePred.highlights.xi_pvp_win_rate_home * 100).toFixed(1)}% Home
            </div>
          </div>
          <div className="rounded-xl border border-white/10 bg-white/[0.02] p-3">
            <div className="text-[11px] text-muted">14-Day Squad Fatigue</div>
            <div className="mt-1 text-lg font-semibold">
              {activePred.highlights.xi_mins_14d_home} vs {activePred.highlights.xi_mins_14d_away} min
            </div>
          </div>
        </div>

        {/* AI Recommended Swaps */}
        {(mode === "bestHome" || mode === "bestAway") && (
          <div className="rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-4">
            <div className="text-xs font-medium uppercase tracking-wider text-emerald-300">
              AI Best-XI Recommended Swaps
            </div>
            <div className="mt-2 flex flex-wrap gap-2">
              {(mode === "bestHome" ? fixture.bestXIHome.swaps : fixture.bestXIAway.swaps).map((s, idx) => (
                <span
                  key={idx}
                  className="rounded-lg border border-white/10 bg-black/30 px-3 py-1.5 text-xs"
                >
                  <span className="text-rose-300 line-through">{s.out}</span> →{" "}
                  <span className="font-medium text-emerald-300">{s.in}</span>{" "}
                  <span className="text-muted">(+{s.delta_xpts.toFixed(2)} xPts)</span>
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Broadcast 2D Tactical Pitch with live chemistry links */}
      <TacticalPitch
        homeName={fixture.homeName}
        awayName={fixture.awayName}
        homePlayers={homeTeam.squad.filter((p) =>
          mode === "bestHome" ? activeHomeNames.has(p.name) : activeHomeNames.has(p.id)
        )}
        awayPlayers={awayTeam.squad.filter((p) =>
          mode === "bestAway" ? activeAwayNames.has(p.name) : activeAwayNames.has(p.id)
        )}
        homeDuos={homeTeam.topDuos}
        awayDuos={awayTeam.topDuos}
        onTogglePlayer={togglePlayer}
      />

      {/* Interactive Squad Pickers */}
      <div className="grid gap-6 md:grid-cols-2">
        {[
          { side: "home" as const, team: homeTeam, activeSet: activeHomeNames, checkByName: mode === "bestHome" },
          { side: "away" as const, team: awayTeam, activeSet: activeAwayNames, checkByName: mode === "bestAway" },
        ].map(({ side, team, activeSet, checkByName }) => (
          <div key={side} className="glass rounded-2xl p-5">
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-lg font-semibold">{team.name}</h3>
                <p className="text-xs text-muted">
                  Click any player to toggle Starter ↔ Bench · Coach: {team.coach || "—"}
                </p>
              </div>
              <span className="rounded-full border border-white/15 px-2.5 py-1 text-xs text-muted">
                {activeSet.size}/11 XI
              </span>
            </div>
            <div className="mt-4 space-y-1.5 max-h-[420px] overflow-y-auto pr-1">
              {team.squad.map((p) => {
                const isStarter = checkByName ? activeSet.has(p.name) : activeSet.has(p.id);
                return (
                  <button
                    key={p.id}
                    onClick={() => togglePlayer(side, p.id)}
                    className={`flex w-full items-center justify-between rounded-xl border px-3 py-2 text-left text-xs transition ${
                      isStarter
                        ? "border-emerald-400/35 bg-emerald-500/10 text-ink"
                        : "border-white/5 bg-white/[0.01] text-muted hover:border-white/20"
                    }`}
                  >
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${
                          POS_BADGE[p.pos] || "border-white/20 text-muted"
                        }`}
                      >
                        {p.pos}
                      </span>
                      <span className={isStarter ? "font-medium" : ""}>{p.name}</span>
                    </div>
                    <div className="flex items-center gap-3 text-[11px] text-muted">
                      <span>G+A {p.gaP90.toFixed(2)}</span>
                      <span>PPG {p.ppg.toFixed(2)}</span>
                      <span>{p.mins14d}m/14d</span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      {/* PvP Nemesis Duels & Top Chemistry Duos */}
      <div className="grid gap-6 md:grid-cols-2">
        <div className="glass rounded-2xl p-5">
          <h3 className="text-lg font-semibold">Head-to-Head PvP Nemesis Duels</h3>
          <p className="mt-1 text-xs text-muted">
            Historical on-pitch record when opposing players faced each other
          </p>
          <div className="mt-4 space-y-2">
            {fixture.pvpDuels.slice(0, 6).map((d, i) => (
              <div
                key={i}
                className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-medium text-ink">{d.homePlayer}</span>{" "}
                  <span className="text-muted">vs</span>{" "}
                  <span className="font-medium text-ink">{d.awayPlayer}</span>
                </div>
                <div className="text-right text-[11px]">
                  <span className={d.homeGdAvg >= 0 ? "text-emerald-300" : "text-rose-300"}>
                    GD {d.homeGdAvg > 0 ? "+" : ""}
                    {d.homeGdAvg.toFixed(2)}
                  </span>{" "}
                  <span className="text-muted">({d.games}g)</span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="glass rounded-2xl p-5">
          <h3 className="text-lg font-semibold">Strongest Teammate Chemistry Duos</h3>
          <p className="mt-1 text-xs text-muted">
            Highest Bayes-shrunk PPG when these teammates share the pitch
          </p>
          <div className="mt-4 space-y-2">
            {[...homeTeam.topDuos.slice(0, 3), ...awayTeam.topDuos.slice(0, 3)].map((d, i) => (
              <div
                key={i}
                className="flex items-center justify-between rounded-xl border border-white/10 bg-white/[0.02] px-3 py-2 text-xs"
              >
                <div>
                  <span className="font-medium text-ink">{d.p1Name}</span>{" "}
                  <span className="text-accent">+</span>{" "}
                  <span className="font-medium text-ink">{d.p2Name}</span>
                </div>
                <div className="text-right text-[11px]">
                  <span className="text-emerald-300">{d.ppg.toFixed(2)} PPG</span>{" "}
                  <span className="text-muted">({d.games}g)</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* 15,325-Match Model Zoo Leaderboard */}
      {zoo && (
        <div className="glass rounded-2xl p-6">
          <h3 className="text-lg font-semibold">
            Multi-League Model Zoo ({zoo.nTotalMatches.toLocaleString()} European Matches →{" "}
            {zoo.nBundesligaOOF.toLocaleString()} Bundesliga OOF)
          </h3>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/10 text-muted">
                <tr>
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">Log Loss ↓</th>
                  <th className="py-2 pr-4">Brier ↓</th>
                  <th className="py-2">Accuracy ↑</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Pro Ensemble + Market Blend", zoo.models.pro_market_blend],
                  ["Bookmaker Implied (Benchmark)", zoo.models.bookmaker],
                  ["Pro 15k Calibrated Ensemble (No Odds)", zoo.models.ens],
                  ["HistGradientBoosting (No Odds)", zoo.models.hgb],
                  ["LightGBM Multi-League (No Odds)", zoo.models.lgb],
                  ["Online Poisson Attack/Defense", zoo.models.pois],
                  ["L2 Logistic Regression (No Odds)", zoo.models.lr],
                ]
                  .filter(([, v]) => Boolean(v))
                  .map(([label, m]) => {
                    const row = m as { log_loss: number; brier: number; accuracy: number };
                    return (
                      <tr key={label as string} className="border-b border-white/5">
                        <td className="py-2.5 pr-4 font-medium text-ink">{label as string}</td>
                        <td className="py-2.5 pr-4">{row.log_loss.toFixed(4)}</td>
                        <td className="py-2.5 pr-4">{row.brier.toFixed(4)}</td>
                        <td className="py-2.5">{(row.accuracy * 100).toFixed(1)}%</td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
