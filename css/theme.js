/* Consica appearance: explicit Light or Dark, without a popup. */
(function () {
  var key = 'consica-theme';
  function read() {
    try {
      var value = localStorage.getItem(key);
      if (value === 'light' || value === 'dark') return value;
      value = localStorage.getItem('theme');
      if (value === 'light' || value === 'dark') return value;
    } catch (_) {}
    return 'light';
  }
  function apply(value) {
    document.documentElement.dataset.theme = value;
    document.documentElement.style.colorScheme = value;
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.content = value === 'dark' ? '#0F0D0B' : '#FDFCFA';
    document.querySelectorAll('[data-theme-toggle]').forEach(function (button) {
      var label = value === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      button.setAttribute('aria-label', label);
      button.title = label;
    });
  }
  apply(read());
  document.addEventListener('click', function (event) {
    if (!event.target.closest('[data-theme-toggle]')) return;
    var value = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(key, value); } catch (_) {}
    if (document.startViewTransition && !matchMedia('(prefers-reduced-motion: reduce)').matches) document.startViewTransition(function () { apply(value); });
    else apply(value);
  });
  window.addEventListener('storage', function (event) { if (event.key === key || event.key === null) apply(read()); });
  document.addEventListener('DOMContentLoaded', function () { apply(document.documentElement.dataset.theme); });
})();