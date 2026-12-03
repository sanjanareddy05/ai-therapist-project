import "dotenv/config";
import { performance } from "node:perf_hooks";
import {
  INDEX_SCHEMA_VERSION,
  createEmbeddings,
  createKnowledgeFingerprint,
  createQdrantClient,
  getChunkStrategyName,
  getCollectionName,
  getEmbeddingModelName,
  loadKnowledgeCorpus,
  writeIndexManifest
} from "../src/knowledge.js";

const EMBEDDING_BATCH_SIZE = 24;
const UPSERT_BATCH_SIZE = 128;

async function main() {
  const startedAt = performance.now();
  const strategyName = getChunkStrategyName();
  const {
    documents,
    sourceManifest,
    corpusVersion
  } = await loadKnowledgeCorpus(strategyName);
  const model = getEmbeddingModelName();
  const embeddings = createEmbeddings();
  const vectors = [];

  console.log(
    `Embedding ${documents.length} chunks from ${sourceManifest.length} version ${corpusVersion} sources (${strategyName}) with ${model}.`
  );
  for (let offset = 0; offset < documents.length; offset += EMBEDDING_BATCH_SIZE) {
    const batch = documents.slice(offset, offset + EMBEDDING_BATCH_SIZE);
    vectors.push(
      ...(await embeddings.embedDocuments(
        batch.map((document) => document.pageContent)
      ))
    );
    console.log(
      `Embedded ${Math.min(offset + batch.length, documents.length)}/${documents.length} chunks.`
    );
  }
  if (
    vectors.length !== documents.length ||
    vectors.some((vector) =>
      !Array.isArray(vector) ||
      vector.length === 0 ||
      !vector.every(Number.isFinite)
    )
  ) {
    throw new Error("The embedding model returned an invalid vector index.");
  }

  const fingerprint = createKnowledgeFingerprint(
    sourceManifest,
    model,
    corpusVersion,
    strategyName
  );
  const collection = getCollectionName(fingerprint);
  const client = createQdrantClient();
  const { exists } = await client.collectionExists(collection);
  if (!exists) {
    await client.createCollection(collection, {
      vectors: { size: vectors[0].length, distance: "Cosine" }
    });
  }

  for (let offset = 0; offset < documents.length; offset += UPSERT_BATCH_SIZE) {
    const batchDocuments = documents.slice(offset, offset + UPSERT_BATCH_SIZE);
    const points = batchDocuments.map((document, batchIndex) => {
      const index = offset + batchIndex;
      return {
        id: document.metadata.pointId,
        vector: vectors[index],
        payload: {
          pageContent: document.pageContent,
          metadata: document.metadata
        }
      };
    });
    await client.upsert(collection, { wait: true, points });
  }

  const count = await client.count(collection, { exact: true });
  if (count.count !== documents.length) {
    throw new Error(
      `Qdrant stored ${count.count} points; expected ${documents.length}.`
    );
  }

  const manifest = {
    schemaVersion: INDEX_SCHEMA_VERSION,
    corpusVersion,
    embeddingModel: model,
    chunkStrategy: strategyName,
    sourceManifest,
    fingerprint,
    collection,
    chunkCount: count.count,
    vectorDimensions: vectors[0].length,
    indexedAt: new Date().toISOString(),
    ingestionSeconds: Number(((performance.now() - startedAt) / 1000).toFixed(2))
  };
  await writeIndexManifest(manifest);
  console.log(JSON.stringify(manifest, null, 2));
}

main().catch((error) => {
  console.error("Knowledge ingestion failed:", error.message);
  console.error(
    "Check that Ollama has the configured embedding model and Qdrant is running (`docker compose up -d qdrant`)."
  );
  process.exitCode = 1;
});
