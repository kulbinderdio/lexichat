import { describe, it, expect } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parse } from "yaml";

/**
 * Harness item 1: one command proves the repo is healthy, and a release cannot be built from
 * code that fails it. Both are easy to break silently — a `;` instead of `&&` in a script, or a
 * dropped `needs:` in a workflow, and failures stop stopping anything.
 */
const root = resolve(__dirname, "..", "..");
const read = (f: string) => readFileSync(resolve(root, f), "utf8");
const scripts: Record<string, string> = JSON.parse(read("package.json")).scripts;

/** Expand `npm run x` references recursively into the leaf commands they execute. */
function leafCommands(cmd: string, seen = new Set<string>()): string[] {
  return cmd.split("&&").map(s => s.trim()).flatMap(part => {
    const m = part.match(/^npm run ([\w:-]+)$/);
    if (!m) return [part];
    const name = m[1];
    if (seen.has(name)) throw new Error(`script cycle at ${name}`);
    const body = scripts[name];
    if (body === undefined) throw new Error(`check runs missing script "${name}"`);
    return leafCommands(body, new Set([...seen, name]));
  });
}

describe("npm run check", () => {
  it("exists", () => {
    expect(scripts.check).toBeDefined();
  });

  it("fails if any type, lint, Rust, frontend or browser check fails", () => {
    // Every step is joined with `&&` all the way down, so the first failure ends the run with
    // its non-zero code. Any `;`, `||` or `|` would let a failure through.
    const leaves = leafCommands(scripts.check);
    for (const c of leaves) {
      expect(c, `"${c}" could swallow a failure`).not.toMatch(/;|\|\||(?<!\|)\|(?!\|)|exit 0|--passWithNoTests/);
    }
    const all = leaves.join("\n");
    expect(all, "types").toMatch(/\btsc --noEmit\b/);
    expect(all, "frontend lint").toMatch(/\beslint\b/);
    expect(all, "Rust lint must deny warnings").toMatch(/cargo clippy .*-D warnings/);
    expect(all, "frontend tests").toMatch(/\bvitest run\b/);
    expect(all, "Rust tests").toMatch(/\bcargo test\b/);
    expect(all, "browser tests").toMatch(/\bplaywright test\b/);
  });
});

describe("release workflow", () => {
  const build = parse(read(".github/workflows/build.yml"));
  const test = parse(read(".github/workflows/test.yml"));

  it("the test workflow can be called from another workflow", () => {
    expect(Object.keys(test.on ?? {})).toContain("workflow_call");
  });

  it("the test workflow runs the full check", () => {
    const runs = Object.values<any>(test.jobs).flatMap(j => j.steps ?? []).map((s: any) => s.run ?? "");
    expect(runs.some((r: string) => /npm run check\b/.test(r))).toBe(true);
  });

  it("a release cannot build until every test passes", () => {
    const jobs: Record<string, any> = build.jobs;
    const testJobs = Object.entries(jobs)
      .filter(([, j]) => j.uses === "./.github/workflows/test.yml")
      .map(([name]) => name);
    expect(testJobs.length, "build.yml must call test.yml").toBeGreaterThan(0);

    const needs = (j: any): string[] => [j?.needs ?? []].flat();
    // Every job that builds or publishes must (transitively) need the test job.
    const dependsOnTests = (name: string, seen = new Set<string>()): boolean => {
      if (testJobs.includes(name)) return true;
      if (seen.has(name)) return false;
      return needs(jobs[name]).some(n => dependsOnTests(n, new Set([...seen, name])));
    };
    for (const name of Object.keys(jobs).filter(n => !testJobs.includes(n))) {
      expect(dependsOnTests(name), `job "${name}" can run before tests pass`).toBe(true);
    }
  });
});
