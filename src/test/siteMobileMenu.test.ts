// @vitest-environment jsdom
import { describe, it, expect, beforeEach } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";

// On a phone the website's top-bar links were hidden ("hidden md:flex") with nothing in their
// place. website/resources/mobile-nav.js adds a menu button that shows them.
const script = readFileSync(join(__dirname, "../../website/resources/mobile-nav.js"), "utf8");
const page = `
<nav class="fixed top-0 w-full">
  <div class="bar">
    <a href="index.html">LexiChat</a>
    <div class="hidden md:flex"><a href="#features">Features</a><a href="models.html">Models</a><a href="docs/index.html">Docs</a></div>
    <div class="right">
      <a href="https://github.com/x" title="LexiChat on GitHub"><svg></svg></a>
      <a href="https://www.youtube.com/@x" title="LexiChat on YouTube"><svg></svg></a>
      <button>Download</button>
    </div>
  </div>
</nav>`;

describe("the website's phone menu", () => {
  beforeEach(() => {
    document.head.innerHTML = "";
    document.body.innerHTML = page;
    new Function(script)();
  });

  it("adds a menu button that opens and closes the links", () => {
    const button = document.querySelector<HTMLButtonElement>("button[aria-controls]")!;
    expect(button.getAttribute("aria-label")).toBe("Menu");
    const panel = document.getElementById(button.getAttribute("aria-controls")!)!;
    expect([...panel.querySelectorAll("a")].map(a => [a.textContent, a.getAttribute("href")])).toEqual([
      ["Features", "#features"], ["Models", "models.html"], ["Docs", "docs/index.html"],
      ["GitHub", "https://github.com/x"], ["YouTube", "https://www.youtube.com/@x"],
    ]);
    expect(button.getAttribute("aria-expanded")).toBe("false");
    button.click();
    expect(button.getAttribute("aria-expanded")).toBe("true");
    panel.querySelector("a")!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(button.getAttribute("aria-expanded")).toBe("false");
  });

  it("closes with Escape, and only shows on phones", () => {
    const button = document.querySelector<HTMLButtonElement>("button[aria-controls]")!;
    button.click();
    document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(button.getAttribute("aria-expanded")).toBe("false");
    expect(document.head.textContent).toMatch(/@media \(max-width: ?767px\)/);
  });
});
