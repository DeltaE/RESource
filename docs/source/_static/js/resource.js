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
