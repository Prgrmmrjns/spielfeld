"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Matchday" },
  { href: "/kickbase", label: "Kickbase Scout", highlight: true },
  { href: "/why-they-won", label: "Why They Won" },
  { href: "/xi-lab", label: "XI Lab" },
  { href: "/model", label: "Model" },
  { href: "/track-record", label: "Track record" },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-[#0c1410]/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-5 py-3.5">
        <Link href="/" className="flex items-center gap-2.5 group">
          <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-emerald-500/20 border border-emerald-400/40 text-xs font-bold text-emerald-300 group-hover:bg-emerald-500/30 transition">
            S
          </span>
          <span className="display text-2xl tracking-wider text-ink">SPIELFELD</span>
        </Link>
        <nav className="flex flex-wrap items-center gap-1.5 text-xs md:text-sm">
          {links.map((l) => {
            const active = pathname === l.href;
            return (
              <Link
                key={l.href}
                href={l.href}
                className={`rounded-full px-3 py-1.5 transition ${
                  active
                    ? "bg-white/15 text-ink font-medium border border-white/20"
                    : l.highlight
                      ? "bg-emerald-500/15 text-emerald-300 border border-emerald-400/30 hover:bg-emerald-500/25"
                      : "text-muted hover:text-ink hover:bg-white/5"
                }`}
              >
                {l.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
