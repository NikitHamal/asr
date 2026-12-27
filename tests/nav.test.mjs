import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import vm from "node:vm";

const ROOT = path.resolve(import.meta.dirname, "..");
const NAV_SRC = fs.readFileSync(path.join(ROOT, "js", "nav.js"), "utf8");
const INDEX_HTML = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");

function makeDom({ hash = "#transcribe" } = {}) {
  const sections = ["transcribe", "benchmarks", "samples"].map((id) => {
    const classes = new Set();
    return {
      id,
      classList: {
        toggle(cls, on) {
          if (on) classes.add(cls);
          else classes.delete(cls);
        },
        contains(cls) {
          return classes.has(cls);
        },
      },
    };
  });

  const tabs = ["transcribe", "benchmarks", "samples"].map((id) => {
    const attrs = new Map([["href", "#" + id]]);
    const tab = {
      classList: { contains: () => false },
      getAttribute(k) {
        return attrs.has(k) ? attrs.get(k) : null;
      },
      setAttribute(k, v) {
        attrs.set(k, String(v));
      },
      removeAttribute(k) {
        attrs.delete(k);
      },
      closest(sel) {
        return sel === "a[href^='#']" ? tab : null;
      },
    };
    return tab;
  });

  const skipLink = {
    classList: { contains: (c) => c === "skip" },
    getAttribute(k) {
      return k === "href" ? "#top" : null;
    },
    closest(sel) {
      return sel === "a[href^='#']" ? skipLink : null;
    },
  };

  let focusedTop = 0;
  const mainTop = {
    id: "top",
    tabIndex: -1,
    focus() {
      focusedTop += 1;
    },
  };

  const listeners = new Map();
  const winListeners = new Map();
  let scrollCalls = 0;
  const pushStates = [];
  const location = { hash };

  const sandbox = {
    location,
    history: {
      pushState(_state, _title, url) {
        pushStates.push(url);
        location.hash = url;
      },
    },
    scrollTo() {
      scrollCalls += 1;
    },
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    document: {
      querySelectorAll(sel) {
        if (sel === "main > section") return sections;
        if (sel === ".tabs a") return tabs;
        return [];
      },
      getElementById(id) {
        return id === "top" ? mainTop : null;
      },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
    },
  };

  vm.runInNewContext(NAV_SRC, sandbox);

  function click(target) {
    let prevented = false;
    const evt = {
      target,
      preventDefault() {
        prevented = true;
      },
    };
    for (const fn of listeners.get("click") || []) fn(evt);
    return { prevented };
  }

  return {
    sections,
    tabs,
    skipLink,
    location,
    click,
    get focusedTop() {
      return focusedTop;
    },
    get scrollCalls() {
      return scrollCalls;
    },
    pushStates,
  };
}

test("index.html wires skip link directly to focusable main#top landmark", () => {
  assert.match(INDEX_HTML, /<a\s+class="skip"\s+href="#top">/);
  assert.match(INDEX_HTML, /<main\s+id="top"\s+tabindex="-1">/);
});

test("skip link focuses main#top without changing hash or active section", () => {
  for (const active of ["transcribe", "benchmarks", "samples"]) {
    const dom = makeDom({ hash: "#" + active });
    assert.equal(dom.sections.find((s) => s.id === active).classList.contains("on"), true);

    const res = dom.click(dom.skipLink);
    assert.equal(res.prevented, true);
    assert.equal(dom.focusedTop, 1);
    assert.equal(dom.location.hash, "#" + active);
    assert.equal(dom.pushStates.length, 0);
    assert.equal(dom.scrollCalls, 0);
    assert.equal(dom.sections.find((s) => s.id === active).classList.contains("on"), true);
    assert.equal(
      dom.tabs.find((t) => t.getAttribute("href") === "#" + active).getAttribute("aria-current"),
      "page"
    );
  }
});

test("regular tab links switch sections and update location hash", () => {
  const dom = makeDom({ hash: "#transcribe" });
  const benchTab = dom.tabs.find((t) => t.getAttribute("href") === "#benchmarks");
  const res = dom.click(benchTab);
  assert.equal(res.prevented, true);
  assert.equal(dom.focusedTop, 0);
  assert.equal(dom.location.hash, "#benchmarks");
  assert.deepEqual(dom.pushStates, ["#benchmarks"]);
  assert.equal(dom.scrollCalls, 1);
  assert.equal(dom.sections.find((s) => s.id === "benchmarks").classList.contains("on"), true);
  assert.equal(dom.sections.find((s) => s.id === "transcribe").classList.contains("on"), false);
  assert.equal(benchTab.getAttribute("aria-current"), "page");
});
