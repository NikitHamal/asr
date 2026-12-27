/* Shows the section named in the address. Standalone, so tabs work while the models load. */
(function () {
  function go() {
    var want = location.hash.slice(1), list = document.querySelectorAll("main > section"), hit = false;
    list.forEach(function (s) { if (s.id === want) hit = true; });
    if (!hit) want = "transcribe";
    list.forEach(function (s) { s.classList.toggle("on", s.id === want); });
    document.querySelectorAll(".tabs a").forEach(function (a) {
      if (a.getAttribute("href") === "#" + want) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
    });
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest("a[href^='#']");
    if (!a) return;
    e.preventDefault();
    if (a.classList.contains("skip")) {
      var target = document.getElementById("top");
      if (target && typeof target.focus === "function") target.focus();
      return;
    }
    if (location.hash !== a.getAttribute("href")) history.pushState(null, "", a.getAttribute("href"));
    go(); scrollTo(0, 0);
  });
  addEventListener("hashchange", go); addEventListener("popstate", go);
  go();
})();
