// ESLint (harness item 1). Typed-free recommended rules for TS + the React hooks rules.
// Rules that already failed when linting was introduced are switched off at the bottom as a
// baseline (listed in the harness PROGRESS.md); remove an entry once its warnings are fixed.
import js from "@eslint/js";
import tseslint from "typescript-eslint";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";

export default tseslint.config(
  { ignores: ["dist/", "src-tauri/", "public/", "website/", "node_modules/", "playwright-report/", "test-results/", "lexichat-harness-plan/"] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["**/*.{ts,tsx,js,mjs}"],
    languageOptions: { globals: { ...globals.browser, ...globals.node } },
    plugins: { "react-hooks": reactHooks },
    rules: {
      "react-hooks/rules-of-hooks": "error",
      "react-hooks/exhaustive-deps": "warn",
      "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_", varsIgnorePattern: "^_" }],
    },
  },
  {
    // Baseline: these already failed when ESLint was introduced (harness item 1).
    rules: {
      "@typescript-eslint/no-explicit-any": "off",
      "@typescript-eslint/no-unused-expressions": "off",
      "no-empty": "off",
    },
  },
);
