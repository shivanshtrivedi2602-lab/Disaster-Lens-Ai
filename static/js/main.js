// Only used on the Route Planning page: show/hide each route on the map.
(function () {
  var toggle = document.getElementById("route-toggle");
  if (!toggle) return;

  var buttons = toggle.querySelectorAll("button");

  function update() {
    buttons.forEach(function (btn) {
      var show = btn.classList.contains("on");
      document.querySelectorAll('.route-line[data-route="' + btn.dataset.route + '"]')
        .forEach(function (line) { line.style.display = show ? "block" : "none"; });
    });
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      btn.classList.toggle("on");
      update();
    });
  });
  update();
})();
