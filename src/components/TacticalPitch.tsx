"use client";

import { useMemo } from "react";

type PitchPlayer = {
  id: string;
  name: string;
  pos: string;
  gaP90: number;
  ppg: number;
  mins14d: number;
};

type PitchDuo = {
  p1: string;
  p2: string;
  games: number;
  ppg: number;
};

function layoutSide(players: PitchPlayer[], isHome: boolean) {
  const groups: Record<string, PitchPlayer[]> = { GK: [], DEF: [], MID: [], FWD: [] };
  for (const p of players.slice(0, 11)) {
    const key = groups[p.pos] ? p.pos : "MID";
    groups[key].push(p);
  }
  // X-coordinates on a 1000 x 600 pitch (home left -> right, away right -> left)
  const xMap: Record<string, number> = isHome
    ? { GK: 78, DEF: 195, MID: 325, FWD: 440 }
    : { GK: 922, DEF: 805, MID: 675, FWD: 560 };

  const placed: (PitchPlayer & { x: number; y: number })[] = [];
  for (const pos of ["GK", "DEF", "MID", "FWD"]) {
    const list = groups[pos];
    const n = list.length;
    if (n === 0) continue;
    const x = xMap[pos];
    list.forEach((p, idx) => {
      const y = ((idx + 1) / (n + 1)) * 520 + 40;
      placed.push({ ...p, x, y });
    });
  }
  return placed;
}

function shortName(full: string) {
  const parts = full.trim().split(/\s+/);
  return parts.length > 1 ? parts[parts.length - 1] : full;
}

export function TacticalPitch({
  homeName,
  awayName,
  homePlayers,
  awayPlayers,
  homeDuos,
  awayDuos,
  onTogglePlayer,
}: {
  homeName: string;
  awayName: string;
  homePlayers: PitchPlayer[];
  awayPlayers: PitchPlayer[];
  homeDuos: PitchDuo[];
  awayDuos: PitchDuo[];
  onTogglePlayer?: (side: "home" | "away", id: string) => void;
}) {
  const homePlaced = useMemo(() => layoutSide(homePlayers, true), [homePlayers]);
  const awayPlaced = useMemo(() => layoutSide(awayPlayers, false), [awayPlayers]);

  const homePosMap = useMemo(() => new Map(homePlaced.map((p) => [p.id, p])), [homePlaced]);
  const awayPosMap = useMemo(() => new Map(awayPlaced.map((p) => [p.id, p])), [awayPlaced]);

  const homeLinks = useMemo(
    () =>
      homeDuos
        .filter((d) => homePosMap.has(d.p1) && homePosMap.has(d.p2))
        .slice(0, 10)
        .map((d) => ({ a: homePosMap.get(d.p1)!, b: homePosMap.get(d.p2)!, ppg: d.ppg })),
    [homeDuos, homePosMap]
  );

  const awayLinks = useMemo(
    () =>
      awayDuos
        .filter((d) => awayPosMap.has(d.p1) && awayPosMap.has(d.p2))
        .slice(0, 10)
        .map((d) => ({ a: awayPosMap.get(d.p1)!, b: awayPosMap.get(d.p2)!, ppg: d.ppg })),
    [awayDuos, awayPosMap]
  );

  return (
    <div className="glass rounded-2xl p-4 md:p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1.5 font-semibold text-home">
            <span className="h-2.5 w-2.5 rounded-full bg-[#3ecf8e]" />
            {homeName}
          </span>
          <span className="text-muted">vs</span>
          <span className="inline-flex items-center gap-1.5 font-semibold text-away">
            <span className="h-2.5 w-2.5 rounded-full bg-[#6aa7e8]" />
            {awayName}
          </span>
        </div>
        <span className="text-[11px] text-muted">
          Glowing lines = strongest teammate chemistry duos · Click any node to bench
        </span>
      </div>

      <div className="w-full overflow-hidden rounded-xl border border-white/10 bg-[#0d1f15]">
        <svg viewBox="0 0 1000 600" className="w-full h-auto block select-none">
          <defs>
            <linearGradient id="turfGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#122b1d" />
              <stop offset="50%" stopColor="#0e2418" />
              <stop offset="100%" stopColor="#0a1b12" />
            </linearGradient>
            <filter id="glow">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Turf background + mowing stripes */}
          <rect x="0" y="0" width="1000" height="600" fill="url(#turfGrad)" />
          {[0, 2, 4, 6, 8].map((i) => (
            <rect
              key={i}
              x={i * 100}
              y="0"
              width="100"
              height="600"
              fill="rgba(255,255,255,0.022)"
            />
          ))}

          {/* Pitch markings */}
          <g stroke="rgba(238,242,230,0.22)" strokeWidth="2" fill="none">
            <rect x="24" y="24" width="952" height="552" rx="4" />
            <line x1="500" y1="24" x2="500" y2="576" />
            <circle cx="500" cy="300" r="78" />
            <circle cx="500" cy="300" r="3" fill="rgba(238,242,230,0.35)" />
            {/* Left penalty & 6-yard box */}
            <rect x="24" y="138" width="142" height="324" />
            <rect x="24" y="218" width="52" height="164" />
            <circle cx="122" cy="300" r="3" fill="rgba(238,242,230,0.35)" />
            {/* Right penalty & 6-yard box */}
            <rect x="834" y="138" width="142" height="324" />
            <rect x="924" y="218" width="52" height="164" />
            <circle cx="878" cy="300" r="3" fill="rgba(238,242,230,0.35)" />
          </g>

          {/* Chemistry duo links (Home emerald, Away sky) */}
          {homeLinks.map((lk, i) => (
            <line
              key={`hl-${i}`}
              x1={lk.a.x}
              y1={lk.a.y}
              x2={lk.b.x}
              y2={lk.b.y}
              stroke="#3ecf8e"
              strokeOpacity={Math.min(0.65, 0.2 + (lk.ppg - 1.2) * 0.35)}
              strokeWidth={lk.ppg >= 2.0 ? 2.6 : 1.5}
              strokeDasharray={lk.ppg >= 2.0 ? undefined : "4 4"}
            />
          ))}
          {awayLinks.map((lk, i) => (
            <line
              key={`al-${i}`}
              x1={lk.a.x}
              y1={lk.a.y}
              x2={lk.b.x}
              y2={lk.b.y}
              stroke="#6aa7e8"
              strokeOpacity={Math.min(0.65, 0.2 + (lk.ppg - 1.2) * 0.35)}
              strokeWidth={lk.ppg >= 2.0 ? 2.6 : 1.5}
              strokeDasharray={lk.ppg >= 2.0 ? undefined : "4 4"}
            />
          ))}

          {/* Player nodes */}
          {[
            { list: homePlaced, side: "home" as const, color: "#3ecf8e", ring: "#a7f3d0" },
            { list: awayPlaced, side: "away" as const, color: "#6aa7e8", ring: "#bae6fd" },
          ].map(({ list, side, color, ring }) =>
            list.map((p) => {
              const hot = p.gaP90 >= 0.5;
              return (
                <g
                  key={`${side}-${p.id}`}
                  transform={`translate(${p.x}, ${p.y})`}
                  onClick={() => onTogglePlayer?.(side, p.id)}
                  className="cursor-pointer"
                >
                  {hot && (
                    <circle r="21" fill="none" stroke={ring} strokeOpacity="0.45" strokeWidth="2" filter="url(#glow)" />
                  )}
                  <circle r="15" fill="#0b1710" stroke={color} strokeWidth="2.5" />
                  <text
                    textAnchor="middle"
                    dy="3.5"
                    fill="#eef2e6"
                    fontSize="9"
                    fontWeight="700"
                    fontFamily="ui-sans-serif, system-ui, sans-serif"
                  >
                    {p.pos}
                  </text>
                  <rect
                    x="-44"
                    y="19"
                    width="88"
                    height="17"
                    rx="5"
                    fill="rgba(8, 16, 12, 0.84)"
                    stroke="rgba(255,255,255,0.12)"
                    strokeWidth="0.8"
                  />
                  <text
                    textAnchor="middle"
                    y="31"
                    fill="#eef2e6"
                    fontSize="10"
                    fontWeight="600"
                    fontFamily="ui-sans-serif, system-ui, sans-serif"
                  >
                    {shortName(p.name).slice(0, 12)}
                  </text>
                  <title>
                    {`${p.name} (${p.pos}) · G+A/90: ${p.gaP90.toFixed(2)} · PPG: ${p.ppg.toFixed(2)} · 14d: ${p.mins14d}m`}
                  </title>
                </g>
              );
            })
          )}
        </svg>
      </div>
    </div>
  );
}
