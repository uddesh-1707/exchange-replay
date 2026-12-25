// Progressive enhancement only: every control still works as a plain form without this module.
const root = document.documentElement;

const saved = localStorage.getItem("exr-theme");
if (saved === "light" || saved === "dark") root.dataset.theme = saved;

document.querySelector("[data-theme-toggle]")?.addEventListener("click", () => {
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  localStorage.setItem("exr-theme", next);
});

// The server sends UTC; show the visitor's own clock.
for (const el of document.querySelectorAll("time[data-local]")) {
  const when = new Date(el.getAttribute("datetime"));
  if (!Number.isNaN(when.getTime())) {
    el.textContent = when.toLocaleString([], { dateStyle: "medium", timeStyle: "medium" });
  }
}

document.querySelector("[data-open-drawer]")?.addEventListener("click", () => {
  document.getElementById("drawer").open = true;
});

// In the hosted demo a step button first picks the acting role through /demo/role, then posts its own form.
async function pickRole(role) {
  const response = await fetch("/demo/role", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ role }),
    redirect: "manual",
  });
  if (response.type !== "opaqueredirect" && !response.ok) throw new Error(`role ${response.status}`);
}

for (const form of document.querySelectorAll("form[data-step-form]")) {
  form.addEventListener("submit", async (event) => {
    const role = form.dataset.role;
    if (!role) return;
    event.preventDefault();
    const button = form.querySelector("button");
    button.setAttribute("aria-busy", "true");
    button.disabled = true;
    try {
      await pickRole(role);
      form.submit();
    } catch {
      button.removeAttribute("aria-busy");
      button.disabled = false;
      const box = document.querySelector("[data-error]");
      box.textContent = "Could not set the role. Check your connection and try again.";
      box.hidden = false;
    }
  });
}

// Live mode: the Live button shows the panel; a run's steps arrive as server-sent events and are drawn with textContent only.
const livePanel = document.querySelector("[data-live]");
const liveToggle = document.querySelector("[data-live-toggle]");
if (livePanel && liveToggle) {
  const replayButton = liveToggle.parentElement.querySelector("button");
  const steps = livePanel.querySelector(".live-steps");
  const errorBox = livePanel.querySelector("[data-live-error]");
  const startButton = livePanel.querySelector("[data-live-start]");
  const READ_LABELS = {
    find_customer: "Looked up the customer",
    get_order: "Read the order",
    get_policy_rules: "Read the exchange policy",
    search_catalog: "Searched the catalog",
    get_variant_availability: "Checked a variant's stock",
  };

  const showMode = (live) => {
    livePanel.hidden = !live;
    liveToggle.setAttribute("aria-pressed", String(live));
    replayButton.setAttribute("aria-pressed", String(!live));
  };
  liveToggle.disabled = false;
  liveToggle.addEventListener("click", () => showMode(true));
  replayButton.addEventListener("click", () => showMode(false));

  const fail = (message) => {
    errorBox.textContent = message;
    errorBox.hidden = false;
    if (startButton) {
      startButton.disabled = false;
      startButton.removeAttribute("aria-busy");
    }
  };
  const addStep = (text, kind = "") => {
    const li = document.createElement("li");
    li.textContent = text;
    if (kind) li.className = kind;
    steps.append(li);
  };
  const describe = (step) => {
    if (step.kind === "read") return `Model call ${step.n}: ${READ_LABELS[step.tool] || "Read the shop"}`;
    if (step.kind === "propose") return `Model call ${step.n}: proposed an exchange for a person to confirm`;
    return `Model call ${step.n}: handed the case to a person`;
  };

  const watch = (url) => {
    const source = new EventSource(url);
    const data = (event) => JSON.parse(event.data);
    source.addEventListener("step", (event) => {
      const step = data(event);
      addStep(describe(step), step.outcome === "ok" ? "" : "bad");
    });
    source.addEventListener("finished", (event) => {
      const done = data(event);
      const refund = done.refund_cents == null ? "" : ` Simulated refund $${(done.refund_cents / 100).toFixed(2)}.`;
      addStep(`Finished after ${done.model_calls} model calls.${refund}${done.plays_in_replay ? " Replay now plays this run." : ""}`, "ok");
      source.close();
      if (startButton) startButton.disabled = false;
    });
    source.addEventListener("stopped", (event) => {
      fail(data(event).message);
      source.close();
    });
    source.onerror = () => {
      if (source.readyState === EventSource.CLOSED) return;
      fail("The live stream was interrupted. Reload the page and try again.");
      source.close();
    };
  };

  startButton?.addEventListener("click", async () => {
    startButton.disabled = true;
    startButton.setAttribute("aria-busy", "true");
    errorBox.hidden = true;
    steps.replaceChildren();
    try {
      const response = await fetch("/live/runs", { method: "POST" });
      const body = await response.json();
      if (response.status !== 202) return fail(body.message || "Could not start a live run.");
      startButton.removeAttribute("aria-busy");
      addStep("Live run started");
      watch(body.events_url);
    } catch {
      fail("Could not reach the server. Check your connection and try again.");
    }
  });

  livePanel.querySelector("[data-live-login]")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorBox.hidden = true;
    try {
      const response = await fetch("/live/login", { method: "POST", body: new URLSearchParams(new FormData(event.target)) });
      // The panel was open when the page reloads, so the visitor lands back on it signed in.
      if (response.ok) {
        location.hash = "live";
        return location.reload();
      }
      fail((await response.json()).message || "Sign-in failed.");
    } catch {
      fail("Could not reach the server. Check your connection and try again.");
    }
  });

  if (location.hash === "#live") showMode(true);
}
