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
