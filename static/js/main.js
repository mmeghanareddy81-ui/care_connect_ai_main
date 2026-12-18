/* CareConnect AI — Frontend UI & Floating AI Chatbox Controller */
(function () {
  const root = document.documentElement;
  const saved = localStorage.getItem("cc_theme");
  const serverTheme = root.getAttribute("data-server-theme");
  const initialTheme = saved || serverTheme || "light";
  applyTheme(initialTheme);

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme === "dark" ? "dark" : "light");
    document.querySelectorAll("[data-theme-icon]").forEach((el) => {
      el.textContent = theme === "dark" ? "☀️" : "🌙";
    });
  }

  window.toggleCareConnectTheme = function () {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("cc_theme", next);
    fetch("/api/theme", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ theme: next })
    }).catch(() => {});
  };

  window.togglePasswordVisibility = function (inputId, btn) {
    const field = document.getElementById(inputId);
    if (!field) return;
    const isHidden = field.type === "password";
    field.type = isHidden ? "text" : "password";
    if (btn) btn.textContent = isHidden ? "Hide" : "Show";
  };

  window.toggleMobileNav = function () {
    const nav = document.getElementById("public-nav-links");
    if (nav) nav.classList.toggle("open");
  };

  window.toggleSidebar = function () {
    const sidebar = document.getElementById("dash-sidebar");
    if (sidebar) sidebar.classList.toggle("open");
  };

  const chatStream = document.getElementById("assistant-chat-stream");
  if (chatStream) {
    chatStream.scrollTop = chatStream.scrollHeight;
  }

  // --------------------------------------------------------------------------
  // Floating AI Chatbox Logic (Connects to existing /assistant when logged in,
  // or clearly labelled Frontend Demo Mode when browsing as a public guest)
  // --------------------------------------------------------------------------
  const chatWindow = document.getElementById("cc-chat-window");
  const chatBody = document.getElementById("cc-chat-body");
  const typingEl = document.getElementById("cc-typing-indicator");
  const chatForm = document.getElementById("cc-chat-form");
  const chatInput = document.getElementById("cc-chat-input");

  window.toggleFloatingChat = function (forceOpen) {
    if (!chatWindow) return;
    const willOpen = typeof forceOpen === "boolean" ? forceOpen : !chatWindow.classList.contains("open");
    chatWindow.classList.toggle("open", willOpen);
    if (willOpen && chatInput) {
      chatInput.focus();
      if (chatBody) chatBody.scrollTop = chatBody.scrollHeight;
    }
  };

  window.sendQuickChatQuestion = function (text) {
    if (!chatInput) return;
    chatInput.value = text;
    submitFloatingChat(text);
  };

  function appendChatBubble(sender, text, tag) {
    if (!chatBody) return;
    const div = document.createElement("div");
    div.className = "cc-msg " + (sender === "user" ? "cc-msg-user" : "cc-msg-bot");

    const body = document.createElement("div");
    body.textContent = text;
    div.appendChild(body);

    if (tag) {
      const meta = document.createElement("div");
      meta.className = "cc-msg-tag";
      meta.textContent = tag;
      div.appendChild(meta);
    }

    if (typingEl && typingEl.parentNode === chatBody) {
      chatBody.insertBefore(div, typingEl);
    } else {
      chatBody.appendChild(div);
    }
    chatBody.scrollTop = chatBody.scrollHeight;
  }

  function demoGuestReply(msg) {
    const q = msg.toLowerCase();
    if (q.includes("chest pain") || q.includes("bleeding") || q.includes("breathe") || q.includes("stroke")) {
      return (
        "Important Emergency Notice: Those symptoms can require immediate emergency care. " +
        "Please call 911 or go to the nearest Emergency Department right away rather than waiting for online chat."
      );
    }
    if (q.includes("understand my symptoms")) {
      return (
        "You can sign in and open the AI Symptom Checker to select multiple symptoms, duration, and severity. " +
        "CareConnect AI organizes plain-language explanations and red-flag warning signs, though it never replaces a doctor's diagnosis."
      );
    }
    if (q.includes("do next")) {
      return (
        "Review your symptom severity and duration. For mild concerns, rest and monitor changes; for persistent or worsening symptoms, " +
        "contact a healthcare professional. If urgent warning signs appear, use Emergency Support or call 911."
      );
    }
    if (q.includes("seek medical attention")) {
      return (
        "Seek immediate emergency attention (call 911) for chest pain, difficulty breathing, sudden face drooping or slurred speech, " +
        "severe bleeding, or fainting. Contact a clinic promptly for high fever, persistent vomiting, or symptoms lasting several days."
      );
    }
    if (q.includes("how does careconnect")) {
      return (
        "CareConnect AI combines a structured Symptom Checker, conversational Health Assistant, saved Medical History, " +
        "and Emergency Support tools to help patients organize symptoms and recognize urgent warning signs safely."
      );
    }
    return (
      "Thank you for your question. CareConnect AI provides educational health guidance only and cannot diagnose conditions. " +
      "Sign in to save your chat history and run full symptom assessments, or consult a licensed healthcare provider for medical advice."
    );
  }

  async function submitFloatingChat(messageText) {
    const text = messageText.trim();
    if (!text) return;

    appendChatBubble("user", text, "");
    if (chatInput) chatInput.value = "";
    if (typingEl) {
      typingEl.classList.add("visible");
      chatBody.scrollTop = chatBody.scrollHeight;
    }

    const isAuthenticated = chatWindow && chatWindow.getAttribute("data-authenticated") === "true";
    const csrfToken = chatWindow ? chatWindow.getAttribute("data-csrf") : "";

    if (isAuthenticated && csrfToken) {
      try {
        const body = new URLSearchParams({
          csrf_token: csrfToken,
          action: "send",
          message: text
        });
        const resp = await fetch("/assistant", {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded" },
          body: body.toString()
        });
        const html = await resp.text();
        const doc = new DOMParser().parseFromString(html, "text/html");
        const aiBubbles = doc.querySelectorAll("#assistant-chat-stream .bubble-ai");
        if (aiBubbles.length > 0) {
          const latest = aiBubbles[aiBubbles.length - 1];
          const textNode = latest.querySelector("div:first-child");
          const metaNode = latest.querySelector(".bubble-meta");
          const reply = textNode ? textNode.textContent.trim() : latest.textContent.trim();
          const tag = metaNode ? metaNode.textContent.trim() : "CareConnect Assistant";
          if (typingEl) typingEl.classList.remove("visible");
          appendChatBubble("bot", reply, tag);
          return;
        }
      } catch (_err) {
        // Fall through cleanly to honest fallback message
      }
    }

    setTimeout(() => {
      if (typingEl) typingEl.classList.remove("visible");
      appendChatBubble(
        "bot",
        demoGuestReply(text),
        isAuthenticated ? "Demo Fallback Response" : "Demo Preview (Sign in to save history)"
      );
    }, 450);
  }

  if (chatForm) {
    chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (chatInput) submitFloatingChat(chatInput.value);
    });
  }
})();
