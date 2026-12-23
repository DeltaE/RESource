// RESource documentation enhancements. Progressive only: the site works without it.
(function () {
  "use strict";
  var doc = document.documentElement;

  // Tab icons, matched by label because the theme links the current tab to "#".
  // The study websites load this file too, so their labels are listed here as well.
  var tabIcons = {
    "Get started": '<path d="M12 15.5 8.5 12c1-4.5 4-8.5 11.5-8.5 0 7.5-4 10.5-8 12Z"/><path d="M8.5 12H5l2-3.5 3-.5M12 15.5V19l3.5-2 .5-3M5 15.5c-1.2 1-1.5 4-1.5 5 1 0 4-.3 5-1.5"/><circle cx="15" cy="9" r="1.3"/>',
    "User guide": '<path d="M4 5.5A1.5 1.5 0 0 1 5.5 4H11v16H5.5A1.5 1.5 0 0 1 4 18.5v-13ZM20 5.5A1.5 1.5 0 0 0 18.5 4H13v16h5.5a1.5 1.5 0 0 0 1.5-1.5v-13Z"/>',
    "Studies": '<path d="m3 6 6-2.5 6 2.5 6-2.5V18l-6 2.5L9 18l-6 2.5V6ZM9 3.5V18M15 6v14.5"/>',
    "Testing": '<rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4V3h6v1M8.5 13l2.5 2.5 4.5-5"/>',
    "Developers": '<path d="m8 7-5 5 5 5M16 7l5 5-5 5M13.5 4.5l-3 15"/>',
    "Overview": '<path d="m3 11 9-7.5 9 7.5M5.5 9.5V20h13V9.5M10 20v-6h4v6"/>',
    "RESource tool": '<path d="M12 2.8 20 7.4v9.2l-8 4.6-8-4.6V7.4l8-4.6Z"/><path d="M4 7.4 12 12l8-4.6M12 12v9.2"/>'
  };
  tabIcons["All studies"] = tabIcons.Studies;
  document.querySelectorAll(".bd-navbar-elements .nav-link").forEach(function (link) {
    var paths = tabIcons[link.textContent.trim()];
    if (!paths) return;
    // The theme does not mark a tab for the home page as current, only links it to "#".
    if (link.getAttribute("href") === "#") link.parentElement.classList.add("current");
    if (link.classList.contains("nav-external")) link.classList.add("rs-tab-tool");
    link.insertAdjacentHTML("afterbegin",
      '<span class="rs-tab-ico" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
      'stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" focusable="false">' + paths + "</svg></span>");
  });

  var isLanding = !!document.querySelector(".rs-hero");
  if (isLanding) {
    document.body.classList.add("rs-landing");
    // Make the hero meet both window edges, wherever the theme places the content column.
    var hero = document.querySelector(".rs-hero");
    var bleed = function () {
      hero.style.marginLeft = "0px";
      var left = hero.parentElement.getBoundingClientRect().left;
      hero.style.width = doc.clientWidth + "px";
      hero.style.marginLeft = -left + "px";
    };
    bleed();
    window.addEventListener("resize", bleed, { passive: true });
  }

  // Studies page: full-window atlas, hover tip, click opens the study card.
  var atlas = document.querySelector(".rs-studies .rs-atlas");
  if (atlas) {
    atlas.classList.add("rs-full");
    var stretch = function () {
      atlas.style.marginLeft = "0px";
      var left = atlas.parentElement.getBoundingClientRect().left;
      atlas.style.width = doc.clientWidth + "px";
      atlas.style.marginLeft = -left + "px";
    };
    stretch();
    window.addEventListener("resize", stretch, { passive: true });

    var tip = document.createElement("div");
    tip.className = "rs-tip";
    tip.setAttribute("aria-hidden", "true");
    atlas.appendChild(tip);
    var cardFor = function (spot) {
      var land = [].find.call(spot.classList, function (c) { return c.indexOf("rs-land-") === 0; });
      return land && atlas.querySelector(".rs-mapcard." + land);
    };
    var open = null;
    var close = function () { if (open) { open.classList.remove("rs-open"); open = null; } };
    atlas.querySelectorAll(".rs-mapcard").forEach(function (card) {
      var x = document.createElement("button");
      x.className = "rs-card-x"; x.type = "button"; x.setAttribute("aria-label", "Close"); x.textContent = "×";
      x.addEventListener("click", function (e) { e.preventDefault(); e.stopPropagation(); close(); });
      card.prepend(x);
    });
    atlas.querySelectorAll("a.rs-spot").forEach(function (spot) {
      var card = cardFor(spot);
      if (!card) return;
      spot.addEventListener("mousemove", function (e) {
        if (open) return;
        var r = atlas.getBoundingClientRect();
        tip.innerHTML = "<b>" + card.querySelector("b").textContent + "</b>" +
          card.querySelector("p").textContent + "<br><span>Click for details</span>";
        tip.style.left = e.clientX - r.left + "px";
        tip.style.top = e.clientY - r.top + "px";
        tip.classList.add("rs-on");
      });
      spot.addEventListener("mouseleave", function () { tip.classList.remove("rs-on"); });
      spot.addEventListener("click", function (e) {
        e.preventDefault(); e.stopPropagation();
        tip.classList.remove("rs-on");
        if (open === card) return close();
        close(); card.classList.add("rs-open"); open = card;
        card.focus({ preventScroll: true });
      });
    });
    atlas.addEventListener("click", function (e) { if (open && !open.contains(e.target)) close(); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
  }

  // Gentle scroll reveal for landing-page cards, skipped under reduced motion.
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (isLanding && !reduce && "IntersectionObserver" in window) {
    doc.classList.add("rs-motion");
    var items = document.querySelectorAll(".rs-card, .rs-stats, .rs-figure, h2.rs-sec");
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("rs-in"); io.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    items.forEach(function (el, i) {
      if (el.tagName !== "H2") el.classList.add("rs-reveal");
      el.style.transitionDelay = (i % 4) * 60 + "ms";
      io.observe(el);
    });
  }

  // Intro replay: the SVG plays once (~4 s) and then rests on the logo.
  var intro = document.querySelector(".rs-intro img");
  var replay = document.querySelector(".rs-replay");
  if (intro && replay && !reduce) {
    var base = intro.getAttribute("src").split("?")[0];
    var showLater = function () {
      replay.hidden = true;
      window.setTimeout(function () { replay.hidden = false; }, 4200);
    };
    showLater();
    replay.addEventListener("click", function () {
      intro.src = base + "?r=" + Date.now(); // a new URL restarts the SVG's CSS animation
      showLater();
    });
  }
})();
