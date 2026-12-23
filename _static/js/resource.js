// RESource documentation enhancements. Progressive only: the site works without it.
(function () {
  "use strict";
  var doc = document.documentElement;

  // The theme does not mark the home page's tab as current, only links it to "#".
  document.querySelectorAll('.bd-navbar-elements .nav-link[href="#"]').forEach(function (link) {
    link.parentElement.classList.add("current");
  });

  // Light/dark switch: one click instead of the theme's menu. The menu's own (hidden) buttons
  // still do the change, so the theme keeps storing the choice.
  var switches = document.querySelectorAll(".theme-switch-container");
  var nextMode = function () { return doc.dataset.theme === "dark" ? "light" : "dark"; };
  var labelSwitches = function () {
    switches.forEach(function (box) {
      box.querySelector(".theme-switch-button").setAttribute("aria-label", "Switch to " + nextMode() + " mode");
    });
  };
  switches.forEach(function (box) {
    var button = box.querySelector(".theme-switch-button");
    button.removeAttribute("data-bs-toggle");
    button.classList.remove("dropdown-toggle");
    button.addEventListener("click", function () {
      box.querySelector('.theme-change-button[data-mode="' + nextMode() + '"]').click();
    });
  });
  labelSwitches();
  new MutationObserver(labelSwitches).observe(doc, { attributes: true, attributeFilter: ["data-theme"] });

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
