// RESource documentation enhancements. Progressive only: the site works without it.
(function () {
  "use strict";
  var doc = document.documentElement;
  var isLanding = !!document.querySelector(".rs-hero");
  if (isLanding) document.body.classList.add("rs-landing");

  // Gentle scroll reveal for landing-page cards, skipped under reduced motion.
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (isLanding && !reduce && "IntersectionObserver" in window) {
    doc.classList.add("rs-motion");
    var items = document.querySelectorAll(".rs-card, .rs-stats, .rs-figure");
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("rs-in"); io.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px" });
    items.forEach(function (el, i) {
      el.classList.add("rs-reveal");
      el.style.transitionDelay = (i % 4) * 60 + "ms";
      io.observe(el);
    });
  }
})();
