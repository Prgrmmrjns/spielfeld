import fs from "node:fs";
import path from "node:path";
import { readFirestoreArtifact } from "@/lib/firebase";
import { WhyTheyWonClient, type AutopsyPayload } from "./WhyTheyWonClient";

export const revalidate = 300;

function readLocalJson<T>(file: string): T | null {
  try {
    return JSON.parse(fs.readFileSync(path.join(process.cwd(), "public", "data", file), "utf-8")) as T;
  } catch {
    return null;
  }
}

export default async function WhyTheyWonPage() {
  const data =
    (await readFirestoreArtifact<AutopsyPayload>("match_autopsy")) ??
    readLocalJson<AutopsyPayload>("match_autopsy.json");

  if (!data || !data.recentMatches?.length) {
    return (
      <div className="mx-auto max-w-4xl px-5 py-16 text-center text-muted">
        Match autopsy data not generated yet. Run <code>python -m pipeline.export.banger_export</code>.
      </div>
    );
  }

  return <WhyTheyWonClient data={data} />;
}
