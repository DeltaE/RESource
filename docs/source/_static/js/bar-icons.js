// Line icons of the top bar: one per tab name, and the search, light/dark and GitHub buttons.
// Styled in css/glass.css. The study websites load this file too, so their tabs are listed here as well.
(function () {
  "use strict";
  var line = function (paths) {
    return '<svg class="rs-line" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" ' +
      'stroke-linecap="round" stroke-linejoin="round" focusable="false" aria-hidden="true">' + paths + "</svg>";
  };

  // Matched by label, because the theme links the current tab to "#".
  var tabIcons = {
    "Get started": '<path d="M12 15.5 8.5 12c1-4.5 4-8.5 11.5-8.5 0 7.5-4 10.5-8 12Z"/><path d="M8.5 12H5l2-3.5 3-.5M12 15.5V19l3.5-2 .5-3M5 15.5c-1.2 1-1.5 4-1.5 5 1 0 4-.3 5-1.5"/><circle cx="15" cy="9" r="1.3"/>',
    "User guide": '<path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H11v16H5.5A1.5 1.5 0 0 1 4 18.5v-13ZM20 5.5A1.5 1.5 0 0 0 18.5 4H13v16h5.5a1.5 1.5 0 0 0 1.5-1.5v-13Z"/>',
    "Studies": '<path d="m3 6 6-2.5 6 2.5 6-2.5V18l-6 2.5L9 18l-6 2.5V6ZM9 3.5V18M15 6v14.5"/>',
    "Testing": '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V3h6v1M8.5 13l2.5 2.5 4.5-5"/>',
    "Developers": '<path d="m8 7-5 5 5 5M16 7l5 5-5 5M13.5 4.5l-3 15"/>',
    "Overview": '<path d="m3 11 9-7.5 9 7.5M5.5 9.5V20h13V9.5M10 20v-6h4v6"/>',
    "Policies": '<path d="M12 3.5v17M8 20.5h8M5 7h14M12 5.5 5 7l-2.5 6.5a2.8 2.8 0 0 0 5 0L5 7M19 7l-2.5 6.5a2.8 2.8 0 0 0 5 0L19 7"/>',
    "RESource tool": '<path d="M12 2.8 20 7.4v9.2l-8 4.6-8-4.6V7.4l8-4.6Z"/><path d="M4 7.4 12 12l8-4.6M12 12v9.2"/>'
  };
  tabIcons["All studies"] = tabIcons.Studies;
  document.querySelectorAll(".bd-navbar-elements .nav-link").forEach(function (link) {
    var paths = tabIcons[link.textContent.trim()];
    if (!paths) return;
    link.insertAdjacentHTML("afterbegin", '<span class="rs-tab-ico">' + line(paths) + "</span>");
  });

  // Right side: the same line style in place of the theme's solid icons. The buttons, their
  // labels and their behaviour stay the theme's own.
  var swap = function (selector, html) {
    document.querySelectorAll(selector).forEach(function (button) {
      button.querySelectorAll("i, svg").forEach(function (old) { old.remove(); });
      button.insertAdjacentHTML("afterbegin", html);
    });
  };
  swap(".bd-header .search-button__button", line('<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>'));
  swap(".bd-header .theme-switch-button",
    '<span class="rs-sun">' + line('<circle cx="12" cy="12" r="4"/><path d="M12 3v1.5M12 19.5V21M3 12h1.5M19.5 12H21M5.6 5.6l1.1 1.1M17.3 17.3l1.1 1.1M5.6 18.4l1.1-1.1M17.3 6.7l1.1-1.1"/>') + "</span>" +
    '<span class="rs-moon">' + line('<path d="M20 14.2A8 8 0 0 1 9.8 4 8 8 0 1 0 20 14.2Z"/>') + "</span>");
  swap('.bd-header .navbar-icon-links a[href*="github.com/"]:not(:has(img))',
    line('<path d="M9 19c-4.3 1.4-4.3-2.5-6-3m12 5v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12.3 12.3 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 4.6 0 0 0 4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21"/>'));
})();
