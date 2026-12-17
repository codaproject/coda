// The overview of one stored case, read from GET /cases/{case_id}.

import {
  NONE,
  caseLabel,
  consented,
  formatAge,
  formatDay,
  formatDuration,
  formatMoment,
  formatSex,
} from "./format.js";

const COHORT_LABELS = { child: "Child", adult: "Adult" };
const SOURCE_LABELS = {
  recording: "Recording",
  clinical_note: "Clinical notes",
};
// What each kind of saved change is called in the activity list
const REVISION_TITLES = {
  recording: "Recording saved",
  notes: "Clinical notes added",
  edit: "Transcript edited",
  inference: "Cause of death generated again",
  metadata: "Case details changed",
};
// Details the design shows that the server does not store yet
const FIELDS_NOT_STORED = ["Subject name", "Place of death", "Village / area"];

const caseId = document.querySelector(".case-layout").dataset.caseId;
const showCodResult = document.body.dataset.showCodResult !== "false";
const message = document.getElementById("case-message");

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function renderBanner(data) {
  const profile = (data.metadata && data.metadata.profile) || {};
  const label = caseLabel(data);
  document.getElementById("case-title").textContent = label;
  document.title = `${label} · CODA`;
  const parts = [];
  if (profile.sex) parts.push(formatSex(profile.sex));
  if (profile.age && profile.age.value != null) {
    parts.push(formatAge(profile.age));
  }
  if (profile.date_of_death) {
    parts.push(`Died ${formatDay(profile.date_of_death)}`);
  }
  document.getElementById("case-summary").textContent = parts.length
    ? parts.join(" · ")
    : "No details recorded";
  document.getElementById("case-recording").hidden = !data.in_progress;
}

function userName(user) {
  return (user && (user.name || user.id)) || "";
}

// The saved changes of the case, newest first, then when it was started
function activityEvents(data) {
  const events = (data.revisions || []).map((revision) => {
    const name = userName(revision.user);
    return {
      at: revision.at,
      title: REVISION_TITLES[revision.kind] || "Case saved",
      detail: name ? `By ${name}` : "",
    };
  });
  events.reverse();
  events.push({ at: data.started_at, title: "Case started", detail: "" });
  return events;
}

function renderActivity(data) {
  const list = document.getElementById("case-activity");
  list.replaceChildren(
    ...activityEvents(data).map((event) => {
      const item = element("li");
      const dot = element("span", "activity-dot");
      dot.setAttribute("aria-hidden", "true");
      const text = element("span", "activity-text");
      text.append(element("span", "activity-title", event.title));
      if (event.detail) {
        text.append(element("span", "activity-detail", event.detail));
      }
      item.append(
        element(
          "span",
          "activity-time",
          formatMoment(event.at, { withTime: true }),
        ),
        dot,
        text,
      );
      return item;
    }),
  );
}

function causeLabel(cause) {
  const codes = Object.values(cause.identifiers || {}).filter(Boolean);
  return codes.length ? `${cause.name} (${codes.join(", ")})` : cause.name;
}

function renderCod(data) {
  const body = document.getElementById("case-cod");
  const latest = (data.inference || []).at(-1);
  if (!latest || !data.top_cause) {
    body.replaceChildren(element("span", "card-missing", "Not generated"));
    return;
  }
  const nodes = [];
  if (showCodResult) {
    nodes.push(
      element("span", "field-name", "Most likely cause"),
      element("span", "field-strong", causeLabel(data.top_cause)),
    );
  } else {
    nodes.push(
      element("span", null, "Generated. Results are hidden in this mode."),
    );
  }
  nodes.push(
    element("span", "field-name", "Generated"),
    // The server gives this time in seconds
    element(
      "span",
      null,
      formatMoment(latest.shown_at * 1000, { withTime: true }),
    ),
    element("span", "field-name", "Made from"),
    element(
      "span",
      null,
      (data.sources || []).map((s) => SOURCE_LABELS[s] || s).join(" · ") ||
        NONE,
    ),
  );
  body.replaceChildren(...nodes);
}

function renderDetails(data) {
  const profile = (data.metadata && data.metadata.profile) || {};
  const rows = [
    ["Case ID", caseLabel(data)],
    ["Sex", formatSex(profile.sex)],
    ["Age at death", formatAge(profile.age)],
    ["Date of death", formatDay(profile.date_of_death)],
    ["Cohort", COHORT_LABELS[profile.cohort] || NONE],
  ];
  // The server gives the length of all recordings of the case together,
  // not of each one
  if (data.duration_s) {
    rows.push(["Recorded in total", formatDuration(data.duration_s)]);
  }
  const list = document.getElementById("case-details");
  list.replaceChildren(
    ...rows.flatMap(([name, value]) => [
      element("dt", null, name),
      element("dd", null, value),
    ]),
    ...FIELDS_NOT_STORED.flatMap((name) => [
      element("dt", null, name),
      element("dd", "not-stored", "Not stored yet"),
    ]),
  );
}

async function load() {
  let response;
  try {
    response = await fetch(`/cases/${encodeURIComponent(caseId)}`);
  } catch {
    message.textContent = "Could not reach the server. Reload to try again.";
    return;
  }
  if (response.status === 404) {
    // An unknown case, or case browsing is off or limited to the server's
    // own machine. The server answers the same for each.
    document.getElementById("case-title").textContent = "Case not found";
    message.textContent =
      "This case does not exist, or stored cases are not available on " +
      "this device.";
    return;
  }
  if (!response.ok) {
    message.textContent = "Could not load the case. Reload to try again.";
    return;
  }
  const data = await response.json();
  renderBanner(data);
  renderActivity(data);
  renderCod(data);
  renderDetails(data);
  message.hidden = true;
  document.getElementById("case-content").hidden = false;
}

if (consented) load();
