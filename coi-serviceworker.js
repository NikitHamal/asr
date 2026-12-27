/*! coi-serviceworker (vendored, credentialless COEP + ?coi=0 kill switch) - MIT License */
/* Enable Cross-Origin Isolation (COOP: same-origin, COEP: credentialless) on static hosts
 * such as GitHub Pages so SharedArrayBuffer and multi-threaded WebAssembly work without
 * blocking cross-origin fetches (Hugging Face, jsDelivr, Google Fonts).
 *
 * Kill switch: append ?coi=0 to any URL to unregister the service worker and run single-threaded.
 */
if (typeof window === "undefined") {
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

  self.addEventListener("fetch", (event) => {
    const req = event.request;
    if (req.cache === "only-if-cached" && req.mode !== "same-origin") {
      return;
    }

    let url;
    try {
      url = new URL(req.url);
    } catch (_) {
      return;
    }

    // Only rewrite same-origin responses; let cross-origin fetches (HF, jsDelivr, fonts) pass through untouched.
    if (url.origin !== self.location.origin) {
      return;
    }

    // Honor ?coi=0 kill switch immediately on navigation requests.
    if (req.mode === "navigate" && url.searchParams.get("coi") === "0") {
      return;
    }

    event.respondWith(
      fetch(req)
        .then((response) => {
          if (response.status === 0) {
            return response;
          }
          const headers = new Headers(response.headers);
          headers.set("Cross-Origin-Opener-Policy", "same-origin");
          headers.set("Cross-Origin-Embedder-Policy", "credentialless");
          return new Response(response.body, {
            status: response.status,
            statusText: response.statusText,
            headers,
          });
        })
        .catch((err) => {
          console.error("[coi-serviceworker] fetch failed:", err);
          throw err;
        })
    );
  });
} else {
  (() => {
    const RELOAD_KEY = "coiReloadedBySelf";
    const getFlag = () => {
      try {
        return window.sessionStorage.getItem(RELOAD_KEY);
      } catch (_) {
        return null;
      }
    };
    const setFlag = (val) => {
      try {
        if (val === null) window.sessionStorage.removeItem(RELOAD_KEY);
        else window.sessionStorage.setItem(RELOAD_KEY, val);
      } catch (_) {}
    };

    const params = new URLSearchParams(window.location.search);
    if (params.get("coi") === "0") {
      setFlag(null);
      if ("serviceWorker" in navigator) {
        navigator.serviceWorker
          .getRegistrations()
          .then((regs) =>
            Promise.all(
              regs
                .filter((r) => {
                  const s = (r.active || r.waiting || r.installing)?.scriptURL || "";
                  return s.includes("coi-serviceworker.js");
                })
                .map((r) => r.unregister())
            )
          )
          .catch(() => {});
      }
      return;
    }

    if (window.crossOriginIsolated) {
      setFlag(null);
      return;
    }

    if (!window.isSecureContext || !("serviceWorker" in navigator)) {
      return;
    }

    // Prevent reload loops if activation failed or the browser blocks isolation.
    if (getFlag() === "1") {
      return;
    }

    const scriptSrc =
      (document.currentScript && document.currentScript.src) ||
      new URL("coi-serviceworker.js", window.location.href).href;

    const triggerReloadOnce = () => {
      if (getFlag() === "1") return;
      setFlag("1");
      window.location.reload();
    };

    navigator.serviceWorker
      .register(scriptSrc)
      .then((registration) => {
        if (registration.active && !navigator.serviceWorker.controller) {
          triggerReloadOnce();
          return;
        }
        const onControllerChange = () => {
          navigator.serviceWorker.removeEventListener("controllerchange", onControllerChange);
          triggerReloadOnce();
        };
        navigator.serviceWorker.addEventListener("controllerchange", onControllerChange);

        const sw = registration.installing || registration.waiting;
        if (sw) {
          sw.addEventListener("statechange", () => {
            if (sw.state === "activated" && !window.crossOriginIsolated) {
              triggerReloadOnce();
            }
          });
        }
      })
      .catch((err) => {
        console.warn("[coi-serviceworker] registration failed; continuing single-threaded:", err);
      });
  })();
}
