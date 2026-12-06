// RESource documentation enhancements. Progressive only: the site works without it.
(function () {
  "use strict";
  var doc = document.documentElement;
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

  // Intro replay, as in RESource Dash: the SVG plays once (~7.2 s) and then rests on the logo.
  var intro = document.querySelector(".rs-intro img");
  var replay = document.querySelector(".rs-replay");
  if (intro && replay && !reduce) {
    var base = intro.getAttribute("src").split("?")[0];
    var showLater = function () {
      replay.hidden = true;
      window.setTimeout(function () { replay.hidden = false; }, 7400);
    };
    showLater();
    replay.addEventListener("click", function () {
      intro.src = base + "?r=" + Date.now(); // a new URL restarts the SVG's CSS animation
      showLater();
    });
  }
})();
