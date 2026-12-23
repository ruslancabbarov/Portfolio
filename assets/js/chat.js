const LOCAL_BACKEND_URL =
    window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1"
        ? "http://127.0.0.1:8787"
        : "";
const BACKEND_URL = (
    LOCAL_BACKEND_URL ||
    window.CHAT_API_BASE_URL ||
    ""
).replace(/\/+$/, "");

const chatHistory = [];
let chatBusy = false;
let lastPing = 0;

/* ---------- Check backend availability ---------- */
function pingServer() {
    if (!BACKEND_URL) return;
    if (Date.now() - lastPing < 8 * 60 * 1000) return;
    lastPing = Date.now();
    fetch(BACKEND_URL + "/", { cache: "no-store" }).catch(() => {});
}
pingServer();
document.getElementById("chatInput").addEventListener("focus", pingServer);

/* ---------- UI helpers ---------- */
const BUBBLE = {
    user: "bg-emerald-500/20 text-emerald-300 p-3 rounded-xl max-w-[85%] ml-auto border border-emerald-500/30 text-right",
    bot: "bg-slate-800/60 text-slate-200 p-3 rounded-xl max-w-[85%] border border-slate-700/50 whitespace-pre-line",
    loading: "bg-slate-800/60 text-slate-400 p-3 rounded-xl max-w-[85%] border border-slate-700/50 italic",
    error: "bg-red-500/10 text-red-400 p-3 rounded-xl max-w-[85%] border border-red-500/20 text-xs"
};

function scrollChat() {
    const box = document.getElementById("chatMessages");
    box.scrollTop = box.scrollHeight;
}

function addBubble(text, type) {
    const div = document.createElement("div");
    div.className = BUBBLE[type];
    div.innerText = text;
    document.getElementById("chatMessages").appendChild(div);
    scrollChat();
    return div;
}

function addSources(bubble, sources) {
    if (!sources || !sources.length) return;
    const d = document.createElement("div");
    d.className = "mt-2 pt-2 border-t border-slate-700/50 text-[11px] text-slate-400";
    d.append("Mənbə: ");
    sources.forEach((s, i) => {
        if (i) d.append(", ");
        if (s.url) {
            const a = document.createElement("a");
            a.href = s.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.className = "underline hover:text-emerald-400";
            a.textContent = s.title;
            d.append(a);
        } else {
            d.append(s.title);
        }
    });
    bubble.appendChild(d);
}

function hideChips() {
    const chips = document.getElementById("chatChips");
    if (chips) chips.classList.add("hidden");
}

function askChip(text) {
    document.getElementById("chatInput").value = text;
    sendMessage();
}

/* ---------- Sending ---------- */
async function streamAnswer(text, bubble) {
    if (!BACKEND_URL) throw new Error("Chat API URL is not configured.");
    const res = await fetch(`${BACKEND_URL}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history: chatHistory.slice(-6) })
    });
    if (!res.ok || !res.body) throw new Error("HTTP " + res.status);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "", full = "", sources = [];

    while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });

        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, nl).trim();
            buf = buf.slice(nl + 1);
            if (!line) continue;
            let ev;
            try { ev = JSON.parse(line); } catch (e) { continue; }
            if (ev.t) {
                if (!full) bubble.className = BUBBLE.bot;   // first token: switch from "loading" look
                full += ev.t;
                bubble.innerText = full;
                scrollChat();
            }
            if (ev.done) sources = ev.sources || [];
        }
    }
    return { answer: full, sources };
}

async function plainAnswer(text) {
    if (!BACKEND_URL) throw new Error("Chat API URL is not configured.");
    const res = await fetch(`${BACKEND_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history: chatHistory.slice(-6) })
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    return { answer: data.answer || "", sources: data.sources || [] };
}

async function sendMessage() {
    if (chatBusy) return;
    const input = document.getElementById("chatInput");
    const text = input.value.trim();
    if (!text) return;

    addBubble(text, "user");
    input.value = "";
    chatBusy = true;
    hideChips();

    const bubble = addBubble("Yazır...", "loading");
    const wakeTimer = setTimeout(() => {
        if (bubble.className === BUBBLE.loading) {
            bubble.innerText = "Server oyanır, 30-60 saniyə çəkə bilər...";
        }
    }, 5000);

    try {
        let result;
        try {
            result = await streamAnswer(text, bubble);
        } catch (streamError) {
            if (bubble.className !== BUBBLE.loading) throw streamError;   // already showing text
            result = await plainAnswer(text);                             // fallback without streaming
        }

        const answer = result.answer.trim() || "Məlumat tapılmadı.";
        bubble.className = BUBBLE.bot;
        bubble.innerText = answer;
        addSources(bubble, result.sources);
        scrollChat();

        chatHistory.push({ role: "user", content: text });
        chatHistory.push({ role: "assistant", content: answer.slice(0, 600) });
    } catch (error) {
        console.error("Chat error:", error);
        bubble.className = BUBBLE.error;
        bubble.innerText = "Xəta: " + error.message + " (F12 → Console-da ətraflı məlumat var)";
    } finally {
        clearTimeout(wakeTimer);
        chatBusy = false;
    }
}