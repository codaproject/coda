// The style switcher in the header. A style changes colours and fonts only,
// see themes.css. The choice is kept in this browser.

export const STYLE_KEY = "codaAppStyle";
export const STYLES = ["design", "classic"];

const select = document.getElementById("style-select");

if (select) {
  const current = document.documentElement.dataset.style;
  select.value = STYLES.includes(current) ? current : STYLES[0];
  select.addEventListener("change", () => {
    document.documentElement.dataset.style = select.value;
    try {
      localStorage.setItem(STYLE_KEY, select.value);
    } catch {
      // Storage can be unavailable, the style then lasts for this page only
    }
  });
}
