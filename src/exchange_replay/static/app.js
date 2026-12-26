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

// Live mode: one stage at a time. Replay shows the guided story, Latest run shows the newest saved live run read-only,
// and Live shows a run's steps as they arrive over server-sent events. Everything is drawn with textContent only.
const livePanel = document.querySelector("[data-live]");
const latestPanel = document.querySelector("[data-latest]");
const story = document.querySelector("[data-story]");
const pill = document.querySelector("[data-pill]");
if (livePanel && latestPanel && story) {
  const modeButtons = [...document.querySelectorAll("[data-mode]")];
  const steps = livePanel.querySelector(".live-steps");
  const meter = livePanel.querySelector("[data-live-meter]");
  const readsUsed = livePanel.querySelector("[data-reads]");
  const errorBox = livePanel.querySelector("[data-live-error]");
  const errorText = livePanel.querySelector("[data-live-error-text]");
  const replayInstead = livePanel.querySelector("[data-use-replay]");
  const startButton = livePanel.querySelector("[data-live-start]");
  const minuteUsed = livePanel.querySelector("[data-minute]");
  const replayReset = livePanel.querySelector("[data-use-replay-reset]");
  const replayNote = livePanel.querySelector("[data-use-replay-note]");
  const storyPill = pill.textContent;
  const PILLS = { replay: storyPill, latest: "Latest live run · read only", live: "Live · NVIDIA free API" };
  const READ_LABELS = {
    find_customer: "Looked up the customer",
    get_order: "Read the order",
    get_policy_rules: "Read the exchange policy",
    search_catalog: "Searched the catalog",
    get_variant_availability: "Checked a variant's stock",
  };
  let watching = false;
  // A status response can name a run whose stream this page already saw end, or failed to open; rejoining it would
  // erase the finished result or loop on a refused stream. A reload is the way back in.
  const endedRuns = new Set();

  // While Live is visible one status poll, never two at once, both refreshes the count (the server's rolling figure,
  // which falls back as dispatches age out of the minute) and joins a run someone else started.
  let minuteTimer = null;
  let polling = false;
  const pollStatus = async () => {
    if (polling) return;
    polling = true;
    try {
      const response = await fetch("/live/status");
      if (!response.ok) throw new Error(`status ${response.status}`);
      const status = await response.json();
      minuteUsed.textContent = String(status.calls_this_minute);
      if (status.active_run_id && !watching && !endedRuns.has(status.active_run_id)) {
        steps.replaceChildren();
        addStep(steps, "A live run is in progress. Watching it.");
        watch(`/live/runs/${status.active_run_id}/events`);
      }
    } catch {
      minuteUsed.textContent = "?";
    } finally {
      polling = false;
    }
  };

  // What the server accepted decides the wording; a proposal the model tried and the server refused is not an exchange.
  const outcomeText = (run, storyLive) => {
    if (run.outcome !== "proposal_ready") return "The server did not accept an exchange, so the case went to a person.";
    if (!run.fits_story) return "The server accepted its exchange. It differs from the story's, so the story does not play it.";
    return storyLive
      ? "The server accepted its exchange, which matches the story's, so new stories can play it."
      : "The server accepted its exchange, which matches the story's, but this app's story does not play saved live runs.";
  };

  const showMode = (mode) => {
    clearInterval(minuteTimer);
    if (mode === "live") {
      pollStatus();
      minuteTimer = setInterval(pollStatus, 3000);
    }
    story.hidden = mode !== "replay";
    livePanel.hidden = mode !== "live";
    latestPanel.hidden = mode !== "latest";
    pill.textContent = PILLS[mode];
    for (const button of modeButtons) button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
    // Fetched on every selection: a cached answer would hide a run finished from another tab or by the presenter.
    if (mode === "latest") loadLatest();
  };
  for (const button of modeButtons) {
    button.disabled = false;
    button.addEventListener("click", () => showMode(button.dataset.mode));
  }

  const fail = (message, offerReplay = false) => {
    errorText.textContent = message;
    replayInstead.hidden = !(offerReplay && livePanel.dataset.canFallback === "1");
    replayReset.hidden = true;
    replayNote.hidden = true;
    errorBox.hidden = false;
    if (startButton) {
      startButton.disabled = false;
      startButton.removeAttribute("aria-busy");
    }
  };
  // The server remembers the choice for this visitor. A story that already pinned a saved live run keeps it, with its
  // progress, unless the visitor agrees to a reset.
  const chooseScripted = async (reset) => {
    replayNote.hidden = true;
    try {
      const response = await fetch("/demo/scripted", { method: "POST", body: new URLSearchParams({ reset: reset ? "1" : "" }) });
      const body = response.ok ? await response.json() : {};
      if (body.scripted) {
        // Land on the story itself, whatever the panel the visitor was in or a run that is still going.
        location.hash = "replay";
        return location.reload();
      }
      if (body.needs_reset) {
        replayNote.textContent = "Your story already started on a saved live run. Resetting it clears your progress.";
        replayNote.hidden = false;
        replayReset.hidden = false;
        return;
      }
    } catch {
      // Reported below.
    }
    replayNote.textContent = "Could not switch to the scripted replay. Try again.";
    replayNote.hidden = false;
  };
  replayInstead.addEventListener("click", () => chooseScripted(false));
  replayReset.addEventListener("click", () => chooseScripted(true));

  const addStep = (list, text, kind = "") => {
    const li = document.createElement("li");
    li.textContent = text;
    if (kind) li.className = kind;
    list.append(li);
  };
  const describe = (step) => {
    const n = step.n ? `Model call ${step.n}: ` : "";
    if (step.kind === "read") return `${n}${READ_LABELS[step.tool] || "Read the shop"}`;
    if (step.kind === "propose") return `${n}${step.rejected ? "tried a proposal the server did not accept" : "proposed an exchange for a person to confirm"}`;
    return `${n}handed the case to a person`;
  };

  const watch = (url) => {
    if (watching) return;
    watching = true;
    const runId = url.split("/")[3];
    meter.hidden = false;
    if (startButton) startButton.disabled = true;
    const source = new EventSource(url);
    const data = (event) => JSON.parse(event.data);
    const end = () => {
      endedRuns.add(runId);
      watching = false;
      source.close();
      if (startButton) startButton.disabled = false;
    };
    source.addEventListener("step", (event) => {
      const step = data(event);
      addStep(steps, describe(step), step.outcome === "ok" ? "" : "bad");
    });
    source.addEventListener("read", (event) => {
      const read = data(event);
      readsUsed.textContent = String(read.reads_used);
      addStep(steps, `Read ${read.reads_used} of 12: ${READ_LABELS[read.tool] || read.tool} ${read.ok ? "returned" : "failed"}`, read.ok ? "" : "bad");
    });
    source.addEventListener("finished", (event) => {
      const done = data(event);
      const refund = done.refund_cents == null ? "" : ` Simulated refund $${(done.refund_cents / 100).toFixed(2)}.`;
      addStep(steps, `Finished after ${done.model_calls} model calls.${refund} ${outcomeText(done, livePanel.dataset.canFallback === "1")}`,
        done.outcome === "proposal_ready" ? "ok" : "bad");
      end();
    });
    source.addEventListener("stopped", (event) => {
      fail(`${data(event).message}`, true);
      end();
    });
    source.onerror = () => {
      fail("The live stream was interrupted. Reload the page to rejoin the run.", true);
      end();
    };
  };

  // Only the newest selection may draw: two overlapping requests could otherwise mix one run's terms with another's steps.
  let latestRequest = 0;
  async function loadLatest() {
    const mine = ++latestRequest;
    const summary = latestPanel.querySelector("[data-latest-summary]");
    const list = latestPanel.querySelector("[data-latest-steps]");
    const terms = latestPanel.querySelector("[data-latest-terms]");
    const storyLive = latestPanel.dataset.storyLive === "1";
    // Nothing from an earlier selection stays on screen while this one loads or if it fails.
    list.replaceChildren();
    terms.replaceChildren();
    terms.hidden = true;
    summary.textContent = "Loading the latest saved run.";
    try {
      const response = await fetch("/live/latest");
      if (!response.ok && response.status !== 404) throw new Error(`latest ${response.status}`);
      const run = response.status === 404 ? null : await response.json();
      if (mine !== latestRequest) return;
      if (run === null) {
        summary.textContent = "No live run has been saved yet.";
        return;
      }
      const when = new Date(run.saved_at * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
      const handoff = run.outcome !== "proposal_ready";
      summary.textContent = `${run.model}, saved ${when}. ${outcomeText(run, storyLive)}`;
      for (const pair of run.pairs) addStep(terms, `${pair.old} replaced by ${pair.new}`);
      if (run.refund_cents != null) addStep(terms, `Simulated refund $${(run.refund_cents / 100).toFixed(2)}`);
      terms.hidden = !terms.childElementCount;
      run.actions.forEach((action, index) => {
        const kind = action.type === "tool" ? "read" : action.type;
        addStep(list, describe({ n: index + 1, kind, tool: action.name, rejected: handoff }));
      });
    } catch {
      if (mine === latestRequest) summary.textContent = "Could not load the latest run. Select Latest run again to retry.";
    }
  }

  startButton?.addEventListener("click", async () => {
    startButton.disabled = true;
    startButton.setAttribute("aria-busy", "true");
    errorBox.hidden = true;
    steps.replaceChildren();
    readsUsed.textContent = "0";
    try {
      const response = await fetch("/live/runs", { method: "POST" });
      const body = await response.json();
      if (response.status !== 202) return fail(body.message || "Could not start a live run.", response.status === 429);
      startButton.removeAttribute("aria-busy");
      addStep(steps, "Live run started");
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

  if (location.hash === "#replay") showMode("replay");
  else if (livePanel.dataset.activeRun) showMode("live");
  else if (location.hash === "#live") showMode("live");
  else if (location.hash === "#latest") showMode("latest");
}
