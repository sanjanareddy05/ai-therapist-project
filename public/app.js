const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const conversation = document.querySelector("#conversation");
const sendButton = document.querySelector("#send-button");

function addMessage(text, role, className = "", sources = []) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}-message ${className}`.trim();

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "m";
    wrapper.append(avatar);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  content.append(bubble);

  if (sources.length) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `Retrieved ${sources.length} source${sources.length === 1 ? "" : "s"}`;
    details.append(summary);

    for (const source of sources) {
      const item = document.createElement("div");
      item.className = "source-item";
      const title = document.createElement("strong");
      title.textContent = `${source.id} · ${source.title}`;
      const path = document.createElement("span");
      path.textContent = source.source;
      const excerpt = document.createElement("p");
      excerpt.textContent = source.excerpt;
      item.append(title, path, excerpt);
      details.append(item);
    }

    content.append(details);
  }

  wrapper.append(content);
  conversation.append(wrapper);
  conversation.scrollTop = conversation.scrollHeight;
  return wrapper;
}

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 120)}px`;
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || sendButton.disabled) return;

  addMessage(message, "user");
  input.value = "";
  input.style.height = "auto";
  input.disabled = true;
  sendButton.disabled = true;
  const typing = addMessage("Taking a moment to think…", "assistant", "typing");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message })
    });
    const result = await response.json();
    typing.remove();

    if (!response.ok) {
      addMessage(result.error || "The message could not be processed.", "assistant");
      return;
    }

    addMessage(result.response, "assistant", "", result.sources || []);
  } catch {
    typing.remove();
    addMessage(
      "I couldn’t reach the local AI service. Please check that the app is running and try again.",
      "assistant"
    );
  } finally {
    input.disabled = false;
    sendButton.disabled = false;
    input.focus();
  }
});
