(function () {
  var input = document.getElementById("models-search");
  if (!input) return;
  var ko = (document.documentElement.lang || "").toLowerCase().indexOf("ko") === 0;
  var pills = Array.prototype.slice.call(document.querySelectorAll("[data-model-track]"));
  var statusEl = document.getElementById("models-filter-status");
  var fleetRows = Array.prototype.slice.call(document.querySelectorAll("#models table tr")).slice(1);
  var stagingRows = Array.prototype.slice.call(document.querySelectorAll("#next-models > .scroll:first-of-type table tr")).slice(1);
  var track = "all";

  var trackMap = {
    "core": "core", "핵심": "core",
    "qualified": "qualified", "검증": "qualified",
    "verifying": "verifying", "검증 중": "verifying"
  };

  function rowTrack(tr) {
    var cells = tr.querySelectorAll("td");
    if (cells.length < 2) return "";
    var raw = (cells[cells.length - 2].textContent || "").trim().toLowerCase();
    return trackMap[raw] || raw;
  }

  function norm(s) {
    return (s || "").toLowerCase().replace(/dsv4\.?1/g, "deepseek-v4.1");
  }

  function apply() {
    var qRaw = (input.value || "").trim().toLowerCase();
    var qNorm = norm(qRaw);
    var shownFleet = 0;
    fleetRows.forEach(function (tr) {
      var t = rowTrack(tr);
      var txt = (tr.textContent || "").toLowerCase();
      var okTrack = track === "all" || track === t;
      var okQuery = !qRaw || txt.indexOf(qRaw) >= 0 || txt.indexOf(qNorm) >= 0;
      var show = okTrack && okQuery;
      tr.hidden = !show;
      if (show) shownFleet++;
    });

    var shownStaging = 0;
    stagingRows.forEach(function (tr) {
      var txt = (tr.textContent || "").toLowerCase();
      var okTrack = track === "all" || track === "staging";
      var okQuery = !qRaw || txt.indexOf(qRaw) >= 0 || txt.indexOf(qNorm) >= 0;
      var show = okTrack && okQuery;
      tr.hidden = !show;
      if (show) shownStaging++;
    });

    if (statusEl) {
      if (ko) {
        statusEl.textContent = "지원 모델 " + shownFleet + "/" + fleetRows.length + " · 준비 중 " + shownStaging + "/" + stagingRows.length;
      } else {
        statusEl.textContent = "Showing " + shownFleet + "/" + fleetRows.length + " fleet models · " + shownStaging + "/" + stagingRows.length + " staging";
      }
    }
  }

  pills.forEach(function (btn) {
    btn.addEventListener("click", function () {
      track = btn.getAttribute("data-model-track") || "all";
      pills.forEach(function (b) { b.setAttribute("aria-pressed", b === btn ? "true" : "false"); });
      apply();
      if (track === "staging") {
        var nextSec = document.getElementById("next-models");
        if (nextSec) nextSec.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  });

  input.addEventListener("input", apply);
  apply();
})();
