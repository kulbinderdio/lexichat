// Phone menu. The top bar's links are hidden below 768px ("hidden md:flex"), so this adds a menu
// button that shows them, with the GitHub and YouTube links, in a panel under the bar.
// Included by every page with a top bar (scripts/models-page.mjs adds it to the model pages).
(function () {
  var nav = document.querySelector("nav.fixed");
  var links = nav && nav.querySelector(".hidden.md\\:flex");
  if (!links) return;

  var css = document.createElement("style");
  css.textContent =
    ".lx-menu-btn{display:none;width:40px;height:40px;flex-shrink:0;align-items:center;justify-content:center;" +
    "border-radius:12px;border:0;background:none;color:#334155;cursor:pointer}" +
    ".lx-menu-btn:hover{background:#f1f5f9}" +
    ".lx-menu{display:none;position:absolute;left:0;right:0;top:100%;background:#fff;border-bottom:1px solid #e2e8f0;" +
    "box-shadow:0 12px 24px rgba(15,23,42,.08);padding:8px 16px 16px}" +
    ".lx-menu.open{display:block}" +
    ".lx-menu a{display:block;padding:12px 8px;font-size:16px;font-weight:500;color:#334155;border-radius:10px;text-decoration:none}" +
    ".lx-menu a:hover{background:#f8fafc;color:#4f46e5}" +
    ".lx-menu hr{border:0;border-top:1px solid #f1f5f9;margin:6px 0}" +
    "@media (max-width: 767px){.lx-menu-btn{display:inline-flex}.lx-icon-link{display:none!important}}";
  document.head.appendChild(css);

  var panel = document.createElement("div");
  panel.className = "lx-menu";
  panel.id = "lx-menu";
  var add = function (href, text, external) {
    var a = document.createElement("a");
    a.href = href;
    a.textContent = text;
    if (external) { a.target = "_blank"; a.rel = "noopener"; }
    panel.appendChild(a);
  };
  links.querySelectorAll("a").forEach(function (a) { add(a.getAttribute("href"), a.textContent.trim(), false); });
  var icons = nav.querySelectorAll('a[title^="LexiChat on "]');
  if (icons.length) panel.appendChild(document.createElement("hr"));
  icons.forEach(function (a) {
    a.classList.add("lx-icon-link"); // the bar has no room for them on a phone; they're in the menu
    add(a.getAttribute("href"), a.title.replace("LexiChat on ", ""), true);
  });
  nav.appendChild(panel);

  var button = document.createElement("button");
  button.type = "button";
  button.className = "lx-menu-btn";
  button.setAttribute("aria-label", "Menu");
  button.setAttribute("aria-controls", panel.id);
  button.setAttribute("aria-expanded", "false");
  button.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
    'stroke-linecap="round"><path d="M4 7h16M4 12h16M4 17h16"/></svg>';
  var bar = links.parentElement;
  (bar.lastElementChild && bar.lastElementChild !== links ? bar.lastElementChild : bar).appendChild(button);

  var setOpen = function (open) {
    panel.classList.toggle("open", open);
    button.setAttribute("aria-expanded", open ? "true" : "false");
  };
  button.addEventListener("click", function (e) { e.stopPropagation(); setOpen(!panel.classList.contains("open")); });
  panel.addEventListener("click", function (e) { if (e.target.closest("a")) setOpen(false); });
  document.addEventListener("click", function (e) { if (!nav.contains(e.target)) setOpen(false); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") setOpen(false); });
})();
