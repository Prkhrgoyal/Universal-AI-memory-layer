import React from "react";
import ReactDOM from "react-dom/client";
import { fetchEventSource } from "@microsoft/fetch-event-source";
import { KeyRound, MessageSquarePlus, Save, Send, Settings } from "lucide-react";
import "./styles.css";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

type Role = "user" | "assistant" | "system";

type ChatMessage = {
  id: string;
  session_id?: string;
  role: Role;
  model: string;
  content: string;
  timestamp?: string;
};

type ChatSession = {
  id: string;
  title: string;
  summary?: string | null;
  created_at: string;
  updated_at: string;
};

type SettingsPayload = {
  openai_api_key: string;
  anthropic_api_key: string;
  gemini_api_key: string;
  groq_api_key: string;
};

type ModelOption = {
  label: string;
  value: string;
  provider?: keyof SettingsPayload;
};

const MODELS: ModelOption[] = [
  { label: "GPT 4o mini", value: "openai:gpt-4o-mini", provider: "openai_api_key" },
  { label: "Claude 3.5 Sonnet", value: "anthropic:claude-3-5-sonnet-latest", provider: "anthropic_api_key" },
  { label: "Gemini 1.5 Flash", value: "gemini:gemini-1.5-flash", provider: "gemini_api_key" },
  { label: "Groq: Llama 3 8B (free tier)", value: "groq:llama3-8b-8192", provider: "groq_api_key" },
  { label: "Ollama: Llama 3 (local)", value: "ollama:llama3" },
];

const EMPTY_SETTINGS: SettingsPayload = {
  openai_api_key: "",
  anthropic_api_key: "",
  gemini_api_key: "",
  groq_api_key: "",
};

function hasConfiguredKey(settings: SettingsPayload) {
  return Object.values(settings).some((key) => key.trim().length > 0);
}

function preferredModel(settings: SettingsPayload) {
  return MODELS.find((option) => option.provider && settings[option.provider].trim()) ?? MODELS[0];
}

class AuthStreamError extends Error {}

function App() {
  const [sessions, setSessions] = React.useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = React.useState<string | null>(null);
  const [messages, setMessages] = React.useState<ChatMessage[]>([]);
  const [model, setModel] = React.useState(MODELS[0].value);
  const [draft, setDraft] = React.useState("");
  const [settings, setSettings] = React.useState<SettingsPayload>(EMPTY_SETTINGS);
  const [settingsOpen, setSettingsOpen] = React.useState(false);
  const [streaming, setStreaming] = React.useState(false);
  const [error, setError] = React.useState("");
  const [replaying, setReplaying] = React.useState(false);
  const activeSessionIdRef = React.useRef<string | null>(null);
  const modelRef = React.useRef(model);
  const settingsRef = React.useRef(settings);
  const isReplayRef = React.useRef(replaying);
  const messagesRef = React.useRef(messages);
  const streamingRef = React.useRef(streaming);

  activeSessionIdRef.current = activeSessionId;
  modelRef.current = model;
  settingsRef.current = settings;
  isReplayRef.current = replaying;
  messagesRef.current = messages;
  streamingRef.current = streaming;

  React.useEffect(() => {
    void loadInitialData();
  }, []);

  React.useEffect(() => () => {
    void finishActiveSession();
  }, []);

  async function loadInitialData() {
    const [sessionResponse, settingsResponse] = await Promise.all([
      fetch(`${API_BASE}/api/sessions`),
      fetch(`${API_BASE}/api/settings`),
    ]);
    const nextSessions = await sessionResponse.json();
    const nextSettings = await settingsResponse.json();
    const mergedSettings = { ...EMPTY_SETTINGS, ...nextSettings };
    setSessions(nextSessions);
    setSettings(mergedSettings);
    setModel(preferredModel(mergedSettings).value);
    if (nextSessions.length > 0) {
      await openSession(nextSessions[0].id);
    }
    // Settings are persisted in local SQLite. Only onboard a genuinely new
    // BYOK user, rather than reopening the key prompt on every page load.
    if (!hasConfiguredKey(mergedSettings)) {
      setSettingsOpen(true);
    }
  }

  async function refreshSessions(nextActiveId?: string) {
    const response = await fetch(`${API_BASE}/api/sessions`);
    const nextSessions = await response.json();
    setSessions(nextSessions);
    if (nextActiveId) {
      setActiveSessionId(nextActiveId);
    }
  }

  async function openSession(sessionId: string) {
    await finishActiveSession();
    const response = await fetch(`${API_BASE}/api/sessions/${sessionId}/messages`);
    const nextMessages = await response.json();
    setActiveSessionId(sessionId);
    setMessages(nextMessages);
    setReplaying(true);
    setError("");
  }

  function startNewChat() {
    void finishActiveSession();
    setActiveSessionId(null);
    setMessages([]);
    setDraft("");
    setReplaying(false);
    setError("");
  }

  async function finishActiveSession() {
    const sessionId = activeSessionIdRef.current;
    if (!sessionId || isReplayRef.current || streamingRef.current) {
      return;
    }
    const activeModel = messagesRef.current[messagesRef.current.length - 1]?.model ?? modelRef.current;
    const selectedModel = MODELS.find((item) => item.value === activeModel) ?? MODELS[0];
    const apiKey = selectedModel.provider ? settingsRef.current[selectedModel.provider].trim() : "";
    try {
      await fetch(`${API_BASE}/api/sessions/${sessionId}/end`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: activeModel, api_key: apiKey }),
        keepalive: true,
      });
      void refreshSessions(sessionId);
    } catch {
      // The chat is already persisted; a missed optional summary is safe to ignore.
    }
  }

  async function saveSettings(nextSettings: SettingsPayload) {
    const response = await fetch(`${API_BASE}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(nextSettings),
    });
    if (!response.ok) {
      setError("Could not save settings.");
      return;
    }
    setSettings(await response.json());
    setSettingsOpen(false);
  }

  async function sendMessage(event?: React.FormEvent) {
    event?.preventDefault();
    const content = draft.trim();
    if (!content || streaming || replaying) {
      return;
    }

    const selectedModel = MODELS.find((item) => item.value === model) ?? MODELS[0];
    const apiKey = selectedModel.provider ? settings[selectedModel.provider].trim() : "";
    if (selectedModel.provider && !apiKey) {
      setSettingsOpen(true);
      setError(`Add an API key for ${selectedModel.label} before sending.`);
      return;
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      model,
      content,
    };
    const assistantId = crypto.randomUUID();
    const nextMessages = [...messages, userMessage];
    setMessages([...nextMessages, { id: assistantId, role: "assistant", model, content: "" }]);
    setDraft("");
    setStreaming(true);
    setError("");

    try {
      await fetchEventSource(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeSessionId,
          model,
          api_key: apiKey,
          messages: nextMessages.map((message) => ({ role: message.role, content: message.content })),
        }),
        onmessage(eventMessage) {
          if (eventMessage.event === "session") {
            const payload = JSON.parse(eventMessage.data);
            setActiveSessionId(payload.session_id);
            activeSessionIdRef.current = payload.session_id;
            void refreshSessions(payload.session_id);
          }
          if (eventMessage.event === "token") {
            const payload = JSON.parse(eventMessage.data);
            setMessages((current) => current.map((message) =>
              message.id === assistantId ? { ...message, content: message.content + payload.content } : message,
            ));
          }
          if (eventMessage.event === "error" || eventMessage.data.includes("[AUTH_ERROR]")) {
            const payload = eventMessage.event === "error" ? JSON.parse(eventMessage.data) : {};
            const message = payload.message || "The provided API key is invalid. Check your settings and try again.";
            if (payload.code === "AUTH_ERROR" || message.includes("[AUTH_ERROR]")) {
              setError(message.replace("[AUTH_ERROR] ", ""));
              throw new AuthStreamError();
            }
            setError(message || "The model request failed.");
          }
        },
        onerror(err) {
          throw err;
        },
      });
    } catch (err) {
      if (!(err instanceof AuthStreamError)) {
        setError(err instanceof Error ? err.message : "The stream failed.");
      }
    } finally {
      setStreaming(false);
      void refreshSessions(activeSessionId ?? undefined);
    }
  }

  const activeSession = sessions.find((session) => session.id === activeSessionId);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span>Universal AI Memory</span>
          <button aria-label="Settings" title="Settings" onClick={() => setSettingsOpen(true)}>
            <Settings size={18} />
          </button>
        </div>

        <button className="new-chat" onClick={startNewChat}>
          <MessageSquarePlus size={18} />
          <span>New Chat</span>
        </button>

        <div className="session-list">
          {sessions.map((session) => (
            <button
              key={session.id}
              className={session.id === activeSessionId ? "session active" : "session"}
              onClick={() => void openSession(session.id)}
            >
              <span>{session.title}</span>
              <time>{new Date(session.updated_at).toLocaleDateString()}{session.summary ? " · summarized" : ""}</time>
            </button>
          ))}
        </div>
      </aside>

      <main className="chat">
        <header className="chat-header">
          <div>
            <p>{activeSession?.title ?? "New chat"}</p>
            <span>{streaming ? "Streaming response" : "Ready"}</span>
          </div>
          <select value={model} onChange={(event) => setModel(event.target.value)}>
            {MODELS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </header>

        {error && <div className="error">{error}</div>}

        <section className="messages" aria-live="polite">
          {messages.length === 0 ? (
            <div className="empty-state">
              <KeyRound size={28} />
              <h1>Start a local BYOK chat</h1>
              <p>Choose a model, add your provider key, and stream responses through the local FastAPI router.</p>
            </div>
          ) : (
            messages.map((message) => (
              <article key={message.id} className={`bubble ${message.role}`}>
                <div className="bubble-meta">
                  <span>{message.role}</span>
                  <small>{message.model}</small>
                </div>
                <p>{message.content || "..."}</p>
              </article>
            ))
          )}
        </section>

        {replaying ? (
          <div className="error">This is a saved session replay. Start a new chat to continue the conversation.</div>
        ) : (
        <form className="composer" onSubmit={(event) => void sendMessage(event)}>
          <textarea
            value={draft}
            placeholder="Message the selected model..."
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void sendMessage();
              }
            }}
          />
          <button type="submit" disabled={streaming || draft.trim().length === 0} aria-label="Send" title="Send">
            <Send size={18} />
          </button>
        </form>
        )}
      </main>

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          onClose={() => setSettingsOpen(false)}
          onSave={(nextSettings) => void saveSettings(nextSettings)}
        />
      )}
    </div>
  );
}

function SettingsModal({
  settings,
  onClose,
  onSave,
}: {
  settings: SettingsPayload;
  onClose: () => void;
  onSave: (settings: SettingsPayload) => void;
}) {
  const [form, setForm] = React.useState(settings);

  function update(key: keyof SettingsPayload, value: string) {
    setForm((current) => ({ ...current, [key]: value }));
  }

  return (
    <div className="modal-backdrop">
      <form
        className="modal"
        onSubmit={(event) => {
          event.preventDefault();
          onSave(form);
        }}
      >
        <header>
          <h2>Provider Keys</h2>
          <p>Keys are saved only in the local SQLite database.</p>
        </header>
        <label>
          OpenAI API key
          <input
            type="password"
            value={form.openai_api_key}
            onChange={(event) => update("openai_api_key", event.target.value)}
          />
        </label>
        <label>
          Anthropic API key
          <input
            type="password"
            value={form.anthropic_api_key}
            onChange={(event) => update("anthropic_api_key", event.target.value)}
          />
        </label>
        <label>
          Gemini API key
          <input
            type="password"
            value={form.gemini_api_key}
            onChange={(event) => update("gemini_api_key", event.target.value)}
          />
        </label>
        <label>
          Groq API key
          <input
            type="password"
            value={form.groq_api_key}
            onChange={(event) => update("groq_api_key", event.target.value)}
          />
        </label>
        <p>Ollama runs locally at <code>http://127.0.0.1:11434</code> and does not need an API key.</p>
        <footer>
          <button type="button" onClick={onClose}>
            Cancel
          </button>
          <button type="submit" className="primary">
            <Save size={17} />
            <span>Save</span>
          </button>
        </footer>
      </form>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
