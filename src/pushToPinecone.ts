import { Pinecone } from "@pinecone-database/pinecone";

import { readFileSync } from "fs";
import path from "path";
import "dotenv/config";
const rootDir = process.cwd();
const jsonPath = path.join(rootDir, "data", "qdrant_import_ready.json");
const localPoints = JSON.parse(readFileSync(jsonPath, "utf-8"));
const pinecone = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY!,
});

const index = pinecone.index("mzd-test").namespace("testcccc");
// 一次插入20個
for (let i = 0; i < localPoints.length; i += 20) {
  const records = localPoints.slice(i, i + 20).map((point: any) => {
    return {
      id: point.id.toString(),
      values: point.vector,
      metadata: point.payload,
    };
  });
  await index.upsert({ records });
}
