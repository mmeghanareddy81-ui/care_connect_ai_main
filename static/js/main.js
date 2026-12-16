/* CareConnect AI — Client UI Interactions */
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

  // Auto-scroll AI Assistant chat stream
  const chatStream = document.getElementById("assistant-chat-stream");
  if (chatStream) {
    chatStream.scrollTop = chatStream.scrollHeight;
  }
})();
