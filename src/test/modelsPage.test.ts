// @ts-expect-error plain JavaScript, no types
import { collect, mainPage, modelPage, tied } from "../../scripts/models-page.mjs";
import { describe, it, expect } from "vitest";

// Harness item 31.
const tasks = [
  { id: "a", title: "Look it up", pass: "Right", prompt: "Read {dir}/x", held_back: false, num_ctx: 1 },
  { id: "b", title: "Change it", pass: "Right", prompt: "Do <b>it</b>", held_back: true, num_ctx: 1 },
];
const sum = (passed: number, runs: number, low: number, high: number, harm = 0) => ({ passed, runs, low, high, harm, seconds: 12.4, calls: 1, tokens_out: 10 });
const model = (name: string, all: object, rows: object[]) => ({ name, all, held_back: sum(0, 0, 0, 100), tasks: rows });
const suite = (date: string) => ({ date, lexichat: "9.9.9", commit: "abcdef1234", released: null, server: "Ollama 1", computer: { chip: "Chip", memory_gb: 64 }, models: {} });
const good = model("good:latest", sum(19, 20, 76, 99), [{ id: "a", ...sum(10, 10, 72, 100), failures: [] },
  { id: "b", ...sum(9, 10, 60, 98), failures: [{ run: 3, harm: false, problems: ["the answer lacks 37"], answer: "<script>alert(1)</script>" }] }]);
const close = model("close:latest", sum(17, 20, 64, 95, 2), [{ id: "a", ...sum(10, 10, 72, 100), failures: [] }, { id: "b", ...sum(7, 10, 40, 89, 2), failures: [] }]);
const far = model("far:latest", sum(4, 10, 17, 60), [{ id: "a", ...sum(4, 10, 17, 69), failures: [] }]);
const at = (folder: string, date: string, ...models: object[]) => ({ folder, suite: suite(date), results: { tasks, models } });

describe("the model results pages", () => {
  const data = collect([at("one", "2026-01-01", far, close, good)]);
  const page: string = mainPage(data);

  it("take their numbers from the results", () => {
    expect(data.models.map((m: { name: string }) => m.name)).toEqual(["good:latest", "close:latest", "far:latest"]);
    for (const text of ["95%", "85%", "40%", "none in 20", "⚠ 2 of 20", "50 runs", "development build abcdef1"]) expect(page).toContain(text);
  });

  it("call overlapping models a tie", () => {
    expect(tied(good.all, close.all)).toBe(true);
    expect(tied(good.all, far.all)).toBe(false);
    expect(page).toContain("good and close are too close to call");
    expect(page).not.toMatch(/far[^.]*too close to call/);
    const own: string = modelPage(data, data.models[2]);
    expect(own).toMatch(/It did worse than .*good.*close/);
  });

  it("never show a task that wasn't run as a failure", () => {
    expect(page.match(/>not run</g)).toHaveLength(1);
    expect(page).not.toContain("0/0");
    expect(page).not.toContain("NaN");
  });

  it("show a model's words as text, never as part of the page", () => {
    const own: string = modelPage(data, data.models[0]);
    expect(own).toContain("&lt;script&gt;alert(1)");
    expect(own).not.toContain("<script>alert(1)");
    expect(page).toContain("Do &lt;b&gt;it&lt;/b&gt;");
  });

  it("round a half up, as people do (23 of 40 is 58%, not 57%)", () => {
    const one = (name: string, passed: number) => model(name, sum(passed, 10, 0, 100), [{ id: "a", ...sum(passed, 10, 0, 100), failures: [] }]);
    const quarter = mainPage(collect([at("q", "2026-01-01", one("w:1", 10), one("x:1", 8), one("y:1", 4), one("z:1", 1))]));
    expect(quarter).toContain("passed in 58% of runs");
  });

  it("know which of two runs on the same day came last", () => {
    const run = (folder: string, started: string, commit: string, ...models: object[]) =>
      ({ folder, suite: { ...suite("2026-01-01"), started, commit }, results: { tasks, models } });
    // Folder names sort by commit, not by time: "…-b…" sorts after "…-a…" but ran first.
    const both = collect([run("2026-01-01-bbbbbbb", "2026-01-01-09-00-00", "bbbbbbb", far), run("2026-01-01-aaaaaaa", "2026-01-01-21-00-00", "aaaaaaa", { ...far, all: sum(10, 10, 72, 100) }, good)]);
    expect(both.models.find((m: { name: string }) => m.name === "far:latest").folder).toBe("2026-01-01-aaaaaaa");
    expect(mainPage(both)).toContain("development build aaaaaaa");
  });

  it("use each model's newest results, and drop results for other tasks", () => {
    const better = { ...far, all: sum(10, 10, 72, 100) };
    const later = collect([at("two", "2026-02-01", better), at("one", "2026-01-01", far, good)]);
    expect(later.models.find((m: { name: string }) => m.name === "far:latest").folder).toBe("two");
    expect(later.models).toHaveLength(2);
    const changed = { ...at("three", "2026-03-01", far), results: { tasks: [tasks[0]], models: [far] } };
    expect(collect([at("one", "2026-01-01", good), changed]).models.map((m: { name: string }) => m.name)).toEqual(["far:latest"]);
  });
});
