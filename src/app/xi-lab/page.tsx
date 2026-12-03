import fs from "node:fs";
import path from "node:path";
import { readFirestoreArtifact } from "@/lib/firebase";
import { XiLabClient, type ModelZooPayload, type XiLabPayload } from "./XiLabClient";

export const revalidate = 300;

function readLocalJson<T>(file: string): T | null {
  try {
    const p = path.join(process.cwd(), "public", "data", file);
    return JSON.parse(fs.readFileSync(p, "utf-8")) as T;
  } catch {
    return null;
  }
}

export default async function XiLabPage() {
  const data = (await readFirestoreArtifact<XiLabPayload>("xi_lab")) ?? readLocalJson<XiLabPayload>("xi_lab.json");
  const zoo = (await readFirestoreArtifact<ModelZooPayload>("model_zoo")) ?? readLocalJson<ModelZooPayload>("model_zoo.json");

  if (!data || !data.fixtures?.length) {
    return (
      <div className="mx-auto max-w-4xl px-5 py-16 text-center text-muted">
        XI Lab data not generated yet. Run <code>python -m pipeline.export.xi_lab_export</code>.
      </div>
    );
  }

  return <XiLabClient data={data} zoo={zoo} />;
}
