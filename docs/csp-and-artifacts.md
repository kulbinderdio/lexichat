# Content Security Policy & the artifact sandbox

The webview CSP is set in `src-tauri/tauri.conf.json` (`app.security.csp`). It's strict by design:
`default-src 'self'`, images/scripts/styles/connections mostly limited to `'self'`, `data:`, `blob:`,
and the Tauri `asset:`/`ipc:` origins — so tool results, charts, and model-authored **artifacts**
(`create_artifact`, rendered in an `sandbox="allow-scripts"` `srcDoc` iframe — see `ArtifactFrame`)
can't phone home or pull remote code.

**Deliberate exception — map tiles** (for interactive street maps): the CSP allows a *scoped* set of
tile hosts — `img-src`/`connect-src` for `*.tile.openstreetmap.org`, `*.basemaps.cartocdn.com`,
`api.mapbox.com`, `*.tiles.mapbox.com`. Map tiles are inherently remote, so this stays. Keep the
allow-list minimal; do not broaden it casually.

**Libraries are BUNDLED, not from a CDN (offline).** The app ships fully offline: no `unpkg.com` /
`cdn.jsdelivr.net` in the CSP any more.
- **Leaflet**: a model map artifact still *writes* a `<script src="…unpkg/jsdelivr…leaflet.js">` (the
  create_artifact guidance tells it to), but `ArtifactFrame` swaps those `<script>`/`<link>` tags for
  the **bundled** `leaflet` (`?raw`-imported, inlined) via `inlineLeaflet()` before the frame renders —
  so no network is needed for the library. Maps use `L.circleMarker` (see the create_artifact prompt),
  so the default `L.marker` PNG — which the CDN img-src used to serve — isn't needed.
- **Mermaid**: a ```` ```mermaid ```` code block renders via `MermaidFrame` — the **bundled** `mermaid`
  runs in the app (`securityLevel:'strict'`) to produce a sanitized SVG, which is shown inside a
  `sandbox="allow-scripts"` iframe. The main document never gets raw HTML (invariant below preserved).

**CSP inheritance — measured, not assumed.** A `srcDoc` iframe (and a `blob:` one) **does** inherit the
creator's CSP, on macOS/WKWebView included. An earlier note here claimed macOS did not; that was wrong
and cost a long debugging session. A document loaded from a real URL is the only kind that gets its own
policy instead of inheriting.

**`dangerousDisableAssetCspModification: ["script-src"]` is load-bearing — do not remove it.**
At compile time Tauri rewrites `script-src`, adding `'self'` plus a sha256 hash per inline script it
injects. Per the CSP spec, **once any hash or nonce source is present, `'unsafe-inline'` is ignored**.
The observed effect: our config says `'unsafe-inline'`, the shipped app enforced
`script-src 'self' … 'sha256-…'×5`, and so **every artifact's inline `<script>` silently did not run** —
maps and charts rendered as static skeletons with no error anywhere, because the page's own error
handlers never executed either. The flag stops that rewrite so the configured `'unsafe-inline'` means
what it says. Verify with the frame probe below, not by reading the config: the config is not the
policy.

**Trade-off:** the main document loses hash-pinning of its scripts, so inline script and inline event
handlers (`<img onerror=…>`) would execute there. That is acceptable *only* because the app never
injects raw HTML — there is no `dangerouslySetInnerHTML` and no `innerHTML =` anywhere in `src/`, so
model output reaches the DOM as escaped React text. **If you ever add raw-HTML rendering, this
combination becomes an XSS-to-IPC path and must be revisited** — the principled alternative is to serve
artifacts from a custom URI scheme with their own CSP response header, keeping the main document pinned.

**Diagnosing a blank/static artifact:** the app writes
`<data-dir>/artifact-frame-probe.json` a few seconds after launch, recording the *real* runtime CSP
(re-fetched from its own URL, since on macOS/Windows Tauri sends CSP as a response header and it cannot
be read from the DOM) and whether each iframe delivery mechanism can execute a script. `ArtifactFrame`
also injects a shim that postMessages a `ready` ping plus any errors; no ping means scripts never ran.
