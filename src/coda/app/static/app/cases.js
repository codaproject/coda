// The list of stored cases, read from GET /cases and sorted in the page.

import {
  NONE,
  ageInDays,
  caseLabel,
  casePath,
  consented,
  formatAge,
  formatDay,
  formatMoment,
  formatSex,
  locale,
} from "./format.js";

const showCodResult = document.body.dataset.showCodResult !== "false";
const table = document.getElementById("cases-table");
const message = document.getElementById("cases-message");

// One row of the table. `keys` holds the value each column sorts by, null
// where the case has none.
function toRow(item) {
  const metadata = item.metadata || {};
  const profile = metadata.profile || {};
  // When the last recording or notes session ended. The list has no time
  // for a later change of the case details.
  const updated = item.ended_at || item.started_at;
  let cod = "Not generated";
  if (item.top_cause) {
    cod = showCodResult ? item.top_cause.name : "Generated";
  }
  return {
    id: caseLabel(item),
    href: casePath(item),
    sex: formatSex(profile.sex),
    age: formatAge(profile.age),
    dod: formatDay(profile.date_of_death),
    cod,
    // The server stores no case status yet, only whether it is being recorded
    status: item.in_progress ? "Recording" : null,
    updated: formatMoment(updated),
    keys: {
      id: caseLabel(item),
      sex: profile.sex || null,
      age: ageInDays(profile.age),
      dod: profile.date_of_death || null,
      cod: item.top_cause ? cod : null,
      status: item.in_progress ? "Recording" : null,
      updated: updated ? new Date(updated).getTime() : null,
    },
  };
}

function compare(a, b, key, direction) {
  const x = a.keys[key];
  const y = b.keys[key];
  // Cases without a value come last in either direction
  if (x == null || y == null) return (x == null) - (y == null);
  const order =
    typeof x === "number" ? x - y : String(x).localeCompare(String(y), locale);
  return direction === "ascending" ? order : -order;
}

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function renderRows(rows) {
  const body = table.tBodies[0];
  body.replaceChildren(
    ...rows.map((row) => {
      const tr = document.createElement("tr");
      const status = document.createElement("td");
      if (row.status) {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = row.status;
        status.append(chip);
      } else {
        status.textContent = NONE;
        status.className = "cell-muted";
      }
      const id = document.createElement("td");
      id.className = "cell-id";
      const link = document.createElement("a");
      link.href = row.href;
      link.textContent = row.id;
      id.append(link);
      tr.append(
        id,
        cell(row.sex),
        cell(row.age),
        cell(row.dod),
        cell(row.cod),
        status,
        cell(row.updated, "cell-muted"),
      );
      return tr;
    }),
  );
}

function setUpSorting(rows) {
  const sort = { key: "updated", direction: "descending" };
  const headers = [...table.tHead.rows[0].cells];

  function apply() {
    for (const th of headers) {
      const on = th.dataset.sort === sort.key;
      th.setAttribute("aria-sort", on ? sort.direction : "none");
      th.querySelector(".sort-arrow").textContent = !on
        ? "↕"
        : sort.direction === "ascending"
          ? "▲"
          : "▼";
    }
    renderRows(
      [...rows].sort((a, b) => compare(a, b, sort.key, sort.direction)),
    );
  }

  for (const th of headers) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sort-button";
    const arrow = document.createElement("span");
    arrow.className = "sort-arrow";
    arrow.setAttribute("aria-hidden", "true");
    button.append(th.textContent, arrow);
    button.addEventListener("click", () => {
      if (sort.key === th.dataset.sort) {
        sort.direction =
          sort.direction === "ascending" ? "descending" : "ascending";
      } else {
        sort.key = th.dataset.sort;
        sort.direction = "ascending";
      }
      apply();
    });
    th.replaceChildren(button);
  }
  apply();
}

async function load() {
  let response;
  try {
    response = await fetch("/cases");
  } catch {
    message.textContent = "Could not reach the server. Reload to try again.";
    return;
  }
  if (response.status === 404) {
    // Case browsing is off, or allowed only on the server's own machine
    message.textContent = "Stored cases are not available on this device.";
    return;
  }
  if (!response.ok) {
    message.textContent = "Could not load the cases. Reload to try again.";
    return;
  }
  const rows = (await response.json()).map(toRow);
  if (!rows.length) {
    message.textContent = "No cases are stored yet.";
    return;
  }
  setUpSorting(rows);
  message.hidden = true;
  table.hidden = false;
}

if (consented) load();
