import "dotenv/config";
import express from "express";
import helmet from "helmet";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { ChatServiceError, respondToMessage } from "./src/chat.js";

const app = express();
const port = Number(process.env.PORT || 3000);
const publicDirectory = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "public"
);

app.use(helmet());
app.use(express.json({ limit: "10kb" }));
app.use(express.static(publicDirectory));

app.get("/api/health", (_request, response) => {
  response.json({ status: "ok" });
});

app.post("/api/chat", async (request, response) => {
  try {
    const result = await respondToMessage(request.body?.message);
    response.json(result);
  } catch (error) {
    if (error instanceof ChatServiceError) {
      response.status(error.statusCode).json({ error: error.message });
      return;
    }

    console.error("Unexpected chat request failure:", error);
    response.status(500).json({ error: "The message could not be processed." });
  }
});

app.listen(port, () => {
  console.log(`Mindful Chat is running at http://localhost:${port}`);
});
