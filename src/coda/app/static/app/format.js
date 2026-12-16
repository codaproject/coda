// How the pages under /app show the values of a case.

export const NONE = "—";

// Whether this browser accepted the onboarding notice, as checked by the
// script at the top of each page. Pages read no case data without it.
export const consented =
  document.documentElement.classList.contains("consented");

export const DAYS_PER_UNIT = {
  hours: 1 / 24,
  days: 1,
  weeks: 7,
  months: 365.25 / 12,
  years: 365.25,
};

const UNIT_LABELS = {
  hours: ["hr", "hrs"],
  days: ["day", "days"],
  weeks: ["wk", "wks"],
  months: ["mo", "mos"],
  years: ["yr", "yrs"],
};
const SEX_LABELS = { female: "Female", male: "Male", ambiguous: "Ambiguous" };

export const locale = document.documentElement.lang || "en";

const dateFormat = new Intl.DateTimeFormat(locale, {
  day: "2-digit",
  month: "short",
  year: "numeric",
});
const dayFormat = new Intl.DateTimeFormat(locale, {
  day: "2-digit",
  month: "short",
});
const timeFormat = new Intl.DateTimeFormat(locale, {
  hour: "2-digit",
  minute: "2-digit",
});

export function formatSex(sex) {
  return SEX_LABELS[sex] || NONE;
}

export function formatAge(age) {
  if (!age || age.value == null || !(age.unit in UNIT_LABELS)) return NONE;
  const [one, many] = UNIT_LABELS[age.unit];
  return `${age.value} ${age.value === 1 ? one : many}`;
}

export function ageInDays(age) {
  if (!age || age.value == null || !(age.unit in DAYS_PER_UNIT)) return null;
  return age.value * DAYS_PER_UNIT[age.unit];
}

// A date of death is a calendar day, so read it without a time zone
export function formatDay(iso) {
  const parts = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso || "");
  if (!parts) return NONE;
  return dateFormat.format(new Date(+parts[1], +parts[2] - 1, +parts[3]));
}

// A moment as "Today 10:52", "Yesterday", "21 Nov" or "21 Nov 2025".
// `withTime` adds the time to days other than today.
export function formatMoment(value, { withTime = false, now = new Date() } = {}) {
  if (value == null || value === "") return NONE;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return NONE;
  const startOfDay = (d) => new Date(d.getFullYear(), d.getMonth(), d.getDate());
  const days = Math.round((startOfDay(now) - startOfDay(date)) / 86400000);
  const time = timeFormat.format(date);
  if (days === 0) return `Today ${time}`;
  let day = dateFormat.format(date);
  if (days === 1) day = "Yesterday";
  else if (date.getFullYear() === now.getFullYear()) day = dayFormat.format(date);
  return withTime ? `${day} ${time}` : day;
}

export function formatDuration(seconds) {
  if (seconds == null) return NONE;
  if (seconds < 60) return `${Math.round(seconds)} sec`;
  return `${Math.round(seconds / 60)} min`;
}

// The ID people know a case by, which is not the ID of its folder
export function caseLabel(item) {
  return (item.metadata && item.metadata.case_id) || item.case_id;
}

export function casePath(item) {
  return `/app/cases/${encodeURIComponent(item.case_id)}`;
}
