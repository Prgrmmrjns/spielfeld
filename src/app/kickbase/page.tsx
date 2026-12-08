import fs from "node:fs";
import path from "node:path";
import { readFirestoreArtifact } from "@/lib/firebase";
import { KickbaseClient, type KickbasePayload } from "./KickbaseClient";

export const revalidate = 300;

function readLocalJson<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(path.join(process.cwd(), "public", "data", file), "utf-8")) as T;
  } catch {
    return null;
  }
}

export default async function KickbasePage() {
  const data =
    (await readFirestoreArtifact<KickbasePayload>("kickbase_scout")) ??
    readLocalJson<KickbasePayload>("kickbase_scout.json");

  if (!data || !data.players?.length) {
    return (
      <div className="mx-auto max-w-4xl px-5 py-16 text-center text-muted">
        Kickbase Scout data not generated yet. Run <code>python -m pipeline.export.banger_export</code>.
      </div>
    );
  }

  return <KickbaseClient data={data} />;
}
