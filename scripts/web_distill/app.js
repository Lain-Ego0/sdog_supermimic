(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const keyMap = {
    KeyW: "w", KeyA: "a", KeyS: "s", KeyD: "d",
    KeyQ: "q", KeyE: "e", Space: "space",
  };
  const held = new Set();
  const buttons = new Map(
    Array.from(document.querySelectorAll("[data-key]")).map((button) => [button.dataset.key, button]),
  );

  function renderButtons() {
    for (const [key, button] of buttons) button.classList.toggle("active", held.has(key));
  }

  async function pushKeys() {
    try {
      await fetch("/api/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keys: Array.from(held) }),
      });
    } catch {
      // The polling loop flips the status dot when the server is gone.
    }
  }

  function setKey(key, down) {
    if (key === "space") {
      if (down) held.clear();
    } else if (down) {
      held.add(key);
    } else {
      held.delete(key);
    }
    renderButtons();
    pushKeys();
  }

  window.addEventListener("keydown", (event) => {
    const key = keyMap[event.code];
    if (!key) return;
    event.preventDefault();
    if (event.repeat) return;
    setKey(key, true);
  });

  window.addEventListener("keyup", (event) => {
    const key = keyMap[event.code];
    if (!key) return;
    event.preventDefault();
    setKey(key, false);
  });

  window.addEventListener("blur", () => {
    held.clear();
    renderButtons();
    pushKeys();
  });

  for (const [key, button] of buttons) {
    button.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      setKey(key, true);
    });
    button.addEventListener("pointerup", () => setKey(key, false));
    button.addEventListener("pointercancel", () => setKey(key, false));
  }

  $("#reset").addEventListener("click", () => fetch("/api/reset", { method: "POST" }));

  async function poll() {
    try {
      const response = await fetch("/api/state", { cache: "no-store" });
      const state = await response.json();
      $("#conn").textContent = "在线";
      $("#dot").classList.add("on");
      $("#fps").textContent = `${state.fps.toFixed(0)} FPS`;
      $("#runState").textContent = state.status;
      $("#step").textContent = state.step;
      $("#vx").textContent = state.command[0].toFixed(2);
      $("#vy").textContent = state.command[1].toFixed(2);
      $("#wz").textContent = state.command[2].toFixed(2);
      $("#valid").textContent = state.depth_valid.toFixed(2);
      $("#loading").classList.add("hidden");
    } catch {
      $("#conn").textContent = "断开";
      $("#dot").classList.remove("on");
    }
  }

  setInterval(poll, 200);
  poll();
  $("#stream").addEventListener("load", () => $("#loading").classList.add("hidden"));
  $("#stream").addEventListener("error", () => $("#loading").classList.remove("hidden"));
})();
