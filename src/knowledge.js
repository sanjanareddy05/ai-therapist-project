import { createHash } from "node:crypto";
import { readFile, readdir, mkdir, writeFile, rename } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { OllamaEmbeddings } from "@langchain/ollama";
import { QdrantClient } from "@qdrant/js-client-rest";

const PROJECT_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  ".."
);
const KNOWLEDGE_DIRECTORY = path.join(PROJECT_ROOT, "knowledge");
const DATASET_MANIFEST_FILE = path.join(KNOWLEDGE_DIRECTORY, "manifest.json");
export const INDEX_MANIFEST_FILE = path.join(
  PROJECT_ROOT,
  ".data",
  "rag-manifest.json"
);
export const INDEX_SCHEMA_VERSION = 3;
export const CHUNK_STRATEGIES = {
  "recursive-small": { type: "recursive", chunkSize: 400, chunkOverlap: 60 },
  markdown: { type: "markdown", chunkSize: 800, chunkOverlap: 120 },
  "recursive-large": { type: "recursive", chunkSize: 1200, chunkOverlap: 180 }
};

export class KnowledgeBaseError extends Error {
  constructor(message) {
    super(message);
    this.name = "KnowledgeBaseError";
  }
}

export function getChunkStrategyName() {
  return process.env.RAG_CHUNK_STRATEGY || "markdown";
}

export function getEmbeddingModelName() {
  return process.env.OLLAMA_EMBEDDING_MODEL || "nomic-embed-text";
}

export function createEmbeddings(modelName = getEmbeddingModelName()) {
  return new OllamaEmbeddings({
    baseUrl: process.env.OLLAMA_BASE_URL || "http://127.0.0.1:11434",
    model: modelName
  });
}

export function createQdrantClient() {
  return new QdrantClient({
    url: process.env.QDRANT_URL || "http://127.0.0.1:6333",
    timeout: 30000,
    checkCompatibility: false
  });
}

async function findKnowledgeFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = [];

  for (const entry of entries) {
    const entryPath = path.join(directory, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await findKnowledgeFiles(entryPath)));
    } else if (entry.isFile() && /\.(md|txt)$/i.test(entry.name)) {
      files.push(entryPath);
    }
  }

  return files.sort((left, right) => left.localeCompare(right));
}

async function readDatasetManifest() {
  try {
    const manifest = JSON.parse(await readFile(DATASET_MANIFEST_FILE, "utf8"));
    if (
      typeof manifest.version !== "string" ||
      !Array.isArray(manifest.documents)
    ) {
      throw new KnowledgeBaseError(
        "knowledge/manifest.json must define a version and document list."
      );
    }
    return manifest;
  } catch (error) {
    if (error instanceof KnowledgeBaseError) throw error;
    if (error.code === "ENOENT") {
      throw new KnowledgeBaseError(
        "knowledge/manifest.json is missing; version the corpus before indexing."
      );
    }
    if (error instanceof SyntaxError) {
      throw new KnowledgeBaseError("knowledge/manifest.json is not valid JSON.");
    }
    throw error;
  }
}

function splitMarkdownAtHeadings(text) {
  const sections = [];
  let currentLines = [];
  let fenced = false;

  for (const line of text.split(/\r?\n/)) {
    if (/^\s*(```|~~~)/.test(line)) fenced = !fenced;
    if (!fenced && /^#{1,3}\s+/.test(line) && currentLines.some((item) => item.trim())) {
      sections.push(currentLines.join("\n").trim());
      currentLines = [];
    }
    currentLines.push(line);
  }
  if (currentLines.some((item) => item.trim())) {
    sections.push(currentLines.join("\n").trim());
  }
  return sections;
}

export async function loadKnowledgeCorpus(
  strategyName = getChunkStrategyName(),
  chunkOptions = {}
) {
  const configuredStrategy = CHUNK_STRATEGIES[strategyName];
  if (!configuredStrategy) {
    throw new KnowledgeBaseError(
      `Unknown chunk strategy "${strategyName}". Choose ${Object.keys(CHUNK_STRATEGIES).join(", ")}.`
    );
  }
  const strategy = {
    ...configuredStrategy,
    ...chunkOptions
  };
  if (
    !Number.isInteger(strategy.chunkSize) ||
    strategy.chunkSize < 100 ||
    strategy.chunkSize > 4000 ||
    !Number.isInteger(strategy.chunkOverlap) ||
    strategy.chunkOverlap < 0 ||
    strategy.chunkOverlap >= strategy.chunkSize
  ) {
    throw new KnowledgeBaseError(
      "Chunk size must be 100–4000 characters and overlap must be non-negative and smaller than chunk size."
    );
  }

  let files;
  try {
    files = await findKnowledgeFiles(KNOWLEDGE_DIRECTORY);
  } catch (error) {
    if (error.code === "ENOENT") {
      throw new KnowledgeBaseError("The knowledge/ directory is missing.");
    }
    throw error;
  }

  const datasetManifest = await readDatasetManifest();
  const declaredSources = [...datasetManifest.documents].sort();
  const sourceRecords = datasetManifest.sources ?? [];
  if (!Array.isArray(sourceRecords)) {
    throw new KnowledgeBaseError(
      "knowledge/manifest.json sources must be an array."
    );
  }
  const sourceMetadata = new Map();
  for (const record of sourceRecords) {
    if (
      !record ||
      typeof record.path !== "string" ||
      typeof record.title !== "string" ||
      typeof record.organization !== "string" ||
      typeof record.license !== "string" ||
      sourceMetadata.has(record.path) ||
      (record.url !== null &&
        record.url !== undefined &&
        (typeof record.url !== "string" ||
          !record.url.startsWith("https://")))
    ) {
      throw new KnowledgeBaseError(
        "Each knowledge source record needs a unique path, title, organization, license, and optional HTTPS URL."
      );
    }
    sourceMetadata.set(record.path, record);
  }
  if (
    sourceRecords.length &&
    JSON.stringify([...sourceMetadata.keys()].sort()) !==
      JSON.stringify(declaredSources)
  ) {
    throw new KnowledgeBaseError(
      "knowledge/manifest.json source provenance must match its document list."
    );
  }
  const actualSources = files
    .map((file) => path.relative(PROJECT_ROOT, file).split(path.sep).join("/"))
    .sort();
  if (JSON.stringify(actualSources) !== JSON.stringify(declaredSources)) {
    throw new KnowledgeBaseError(
      "The knowledge corpus differs from knowledge/manifest.json. Update the versioned manifest before ingesting."
    );
  }

  const sourceManifest = [];
  const documents = [];
  for (const file of files) {
    const content = (await readFile(file, "utf8")).trim();
    if (!content) {
      throw new KnowledgeBaseError(
        `${path.relative(PROJECT_ROOT, file)} is empty and cannot be indexed.`
      );
    }

    const source = path.relative(PROJECT_ROOT, file).split(path.sep).join("/");
    const provenance = sourceMetadata.get(source);
    const title =
      provenance?.title ||
      content.match(/^#\s+(.+)$/m)?.[1] ||
      path.basename(file);
    const hash = createHash("sha256").update(content).digest("hex");
    sourceManifest.push({
      source,
      sha256: hash,
      title,
      url: provenance?.url || null,
      organization: provenance?.organization || null,
      license: provenance?.license || null,
      licenseUrl: provenance?.licenseUrl || null
    });
    const baseDocument = new Document({
      pageContent: content,
      metadata: {
        source,
        title,
        datasetVersion: datasetManifest.version,
        sourceUrl: provenance?.url || null,
        sourceOrganization: provenance?.organization || null,
        sourceLicense: provenance?.license || null,
        licenseUrl: provenance?.licenseUrl || null
      }
    });

    const sections = strategy.type === "markdown"
      ? splitMarkdownAtHeadings(content)
      : [content];
    for (const section of sections) {
      documents.push(new Document({
        pageContent: section,
        metadata: baseDocument.metadata
      }));
    }
  }

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: strategy.chunkSize,
    chunkOverlap: strategy.chunkOverlap
  });
  const chunks = await splitter.splitDocuments(documents);
  const seenPointIds = new Set();
  const indexedDocuments = chunks.map((document, index) => {
    const chunkId = `${document.metadata.source}#${index}`;
    const pointId = Number.parseInt(
      createHash("sha256").update(chunkId).digest("hex").slice(0, 13),
      16
    );
    if (seenPointIds.has(pointId)) {
      throw new KnowledgeBaseError("A Qdrant point ID collision was detected.");
    }
    seenPointIds.add(pointId);
    return new Document({
      pageContent: document.pageContent,
      metadata: { ...document.metadata, chunkId, pointId }
    });
  });

  return {
    documents: indexedDocuments,
    sourceManifest,
    corpusVersion: datasetManifest.version,
    strategy
  };
}

export function createKnowledgeFingerprint(
  sourceManifest,
  model,
  corpusVersion,
  strategyName
) {
  return createHash("sha256")
    .update(JSON.stringify({
      schemaVersion: INDEX_SCHEMA_VERSION,
      corpusVersion,
      model,
      strategyName,
      sourceManifest
    }))
    .digest("hex");
}

export function getCollectionName(fingerprint) {
  const prefix = (process.env.QDRANT_COLLECTION_PREFIX || "mindful")
    .toLowerCase()
    .replace(/[^a-z0-9_-]/g, "_")
    .slice(0, 32);
  return `${prefix}_${fingerprint.slice(0, 24)}`;
}

export async function writeIndexManifest(manifest) {
  await mkdir(path.dirname(INDEX_MANIFEST_FILE), { recursive: true });
  const temporaryFile = `${INDEX_MANIFEST_FILE}.tmp`;
  await writeFile(temporaryFile, JSON.stringify(manifest, null, 2), "utf8");
  await rename(temporaryFile, INDEX_MANIFEST_FILE);
}

async function readIndexManifest() {
  try {
    return JSON.parse(await readFile(INDEX_MANIFEST_FILE, "utf8"));
  } catch (error) {
    if (error.code === "ENOENT") {
      throw new KnowledgeBaseError(
        "The Qdrant index is missing. Run `npm run ingest` to build it."
      );
    }
    if (error instanceof SyntaxError) {
      throw new KnowledgeBaseError(
        "The local RAG manifest is invalid. Run `npm run ingest` to rebuild it."
      );
    }
    throw error;
  }
}

async function scrollCollection(client, collectionName) {
  const documents = [];
  let offset;
  do {
    const page = await client.scroll(collectionName, {
      limit: 256,
      offset,
      with_payload: true,
      with_vector: false
    });
    for (const point of page.points) {
      const payload = point.payload;
      if (
        typeof payload?.pageContent !== "string" ||
        typeof payload?.metadata?.chunkId !== "string"
      ) {
        throw new KnowledgeBaseError(
          "The Qdrant collection contains invalid document payloads; re-run `npm run ingest`."
        );
      }
      documents.push(new Document({
        pageContent: payload.pageContent,
        metadata: payload.metadata,
        id: String(point.id)
      }));
    }
    offset = page.next_page_offset;
  } while (offset !== null && offset !== undefined);
  return documents;
}

async function loadIndexedStore() {
  const manifest = await readIndexManifest();
  const { sourceManifest, corpusVersion } = await loadKnowledgeCorpus();
  const strategyName = getChunkStrategyName();
  const fingerprint = createKnowledgeFingerprint(
    sourceManifest,
    getEmbeddingModelName(),
    corpusVersion,
    strategyName
  );
  if (
    manifest.schemaVersion !== INDEX_SCHEMA_VERSION ||
    manifest.fingerprint !== fingerprint ||
    manifest.collection !== getCollectionName(fingerprint)
  ) {
    throw new KnowledgeBaseError(
      "The Qdrant index is stale or incompatible. Run `npm run ingest` to rebuild it."
    );
  }

  const client = createQdrantClient();
  const collection = await client.collectionExists(manifest.collection);
  if (!collection.exists) {
    throw new KnowledgeBaseError(
      "The indexed Qdrant collection is missing. Run `npm run ingest` to rebuild it."
    );
  }
  const documents = await scrollCollection(client, manifest.collection);
  if (documents.length !== manifest.chunkCount) {
    throw new KnowledgeBaseError(
      "The Qdrant collection is incomplete. Run `npm run ingest` to rebuild it."
    );
  }
  const embeddings = createEmbeddings();

  return {
    documents,
    async denseSearch(query, limit) {
      const vector = await embeddings.embedQuery(query);
      const result = await client.query(manifest.collection, {
        query: vector,
        limit,
        with_payload: true
      });
      return result.points.map((point) => ({
        document: new Document({
          pageContent: point.payload.pageContent,
          metadata: point.payload.metadata,
          id: String(point.id)
        }),
        score: point.score
      }));
    }
  };
}

let knowledgeStorePromise;

export function getKnowledgeStore() {
  if (!knowledgeStorePromise) {
    knowledgeStorePromise = loadIndexedStore().catch((error) => {
      knowledgeStorePromise = undefined;
      throw error;
    });
  }
  return knowledgeStorePromise;
}
