// Keyboard shortcuts for the terminal pages. Rows are focusable <tr> elements, so
// j/k only move focus; Enter on a row is handled by its own hx-trigger.
"use strict";

const PAGES = { b: "/", p: "/planner", d: "/drift" };

function rows() {
  return Array.from(document.querySelectorAll("table[data-keys='rows'] tbody tr[tabindex]"));
}

function moveRow(step) {
  const all = rows();
  if (all.length === 0) return;
  const current = all.indexOf(document.activeElement);
  const next = current === -1 ? 0 : Math.min(Math.max(current + step, 0), all.length - 1);
  all[next].focus();
  all[next].scrollIntoView({ block: "nearest" });
}

document.addEventListener("keydown", (event) => {
  const typing = event.target.closest("input, select, textarea");
  if (typing || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === "j") moveRow(1);
  else if (event.key === "k") moveRow(-1);
  else if (event.key === "/") {
    event.preventDefault();
    document.querySelector("form select, form input")?.focus();
  } else if (PAGES[event.key]) window.location.assign(PAGES[event.key]);
});
