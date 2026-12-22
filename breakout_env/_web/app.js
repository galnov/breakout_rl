// =====================================================================================
//  Pixel Breakout - the web page of breakout_env (shown by breakout_env.show_game in Streamlit).
//  game.js: the game, a copy of _game.py.  The AI: the students' networks as .onnx files, run in the
//  browser with ONNX Runtime Web (ort.wasm.min.js), so the game runs at full speed with no server round trips.
// =====================================================================================
(() => {
  const { C, Board, seeded } = window.Breakout;
  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const COLORS = ["#e5484d", "#f08c2e", "#f2c94c", "#4cb782", "#3e8ed0"];   // one color per brick row
  const MOVES = [0, -1, 1];                                                 // stay, left, right

  const S = {
    mode: "race",            // "race" (you vs AI) | "watch" (the AI alone)
    phase: "menu",           // "menu" | "live" | "over"
    paused: false,
    you: null, ai: null,
    prevYou: null, prevAi: null,
    acc: 0,
    decision: null,          // the AI's next move, worked out ahead: { token, move } (null while it is computing)
    nets: [],                // [{ name, session }]
    net: null,
    info: null,              // the AI's last decision: { action, probs }
    target: null,            // where you want your paddle (screen pixels)
    keys: { left: false, right: false },
    sound: true,
    sparks: [],
    restartAt: 0,
    token: 0,
    agentsKey: null,
  };

  // ---------------------------------------------------------------- Streamlit
  const toStreamlit = (type, data = {}) =>
    window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
  let lastHeight = 0;
  function reportHeight() {
    const h = Math.ceil(document.documentElement.scrollHeight);
    if (h !== lastHeight) { lastHeight = h; toStreamlit("streamlit:setFrameHeight", { height: h }); }
  }
  new ResizeObserver(reportHeight).observe(document.body);

  let started = false;
  window.addEventListener("message", (e) => {
    const d = e.data;
    if (!d || d.type !== "streamlit:render") return;
    const agents = (d.args && d.args.agents) || [];
    const key = agents.map((a) => a.name + ":" + a.onnx.length + ":" + a.onnx.slice(-32)).join("|");
    if (key === S.agentsKey) return;                     // the same networks: nothing to do
    S.agentsKey = key;
    loadNets(agents).then(start);
  });
  toStreamlit("streamlit:componentReady", { apiVersion: 1 });
  // opened on its own (not inside Streamlit): play against the scripted player
  setTimeout(() => { if (S.agentsKey === null) { S.agentsKey = ""; loadNets([]).then(start); } }, 2000);
  function start() {
    if (started) return;
    started = true;
    setMode(S.mode);
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------- the networks
  function b64ToBytes(b64) {
    const bin = atob(b64), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  let loadId = 0;
  async function loadNets(agents) {
    const id = ++loadId;                                  // only the newest call counts
    $("status").textContent = agents.length ? "Loading the networks…" : "";
    const nets = [], errors = [];
    if (agents.length) {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL(".", window.location.href).href;
    }
    for (const a of agents) {
      try {
        const session = await ort.InferenceSession.create(b64ToBytes(a.onnx), { executionProviders: ["wasm"] });
        nets.push({ name: a.name, session, input: session.inputNames[0], output: session.outputNames[0] });
      } catch (err) {
        errors.push(`${a.name}: ${err.message || err}`);
      }
    }
    if (id !== loadId) return;
    S.nets = nets;
    const sel = $("stage");
    if (S.nets.length) {
      sel.innerHTML = S.nets.map((n, i) => `<option value="${i}"></option>`).join("");
      S.nets.forEach((n, i) => { sel.options[i].textContent = n.name; });
      sel.value = "0";
    } else {
      sel.innerHTML = `<option value="-1">Scripted player (no network yet)</option>`;
    }
    $("banner").hidden = true;
    if (errors.length) showBanner("Could not load: " + errors.join("; "));
    else if (!agents.length) showBanner("No network was given to show_game, so the AI is a simple scripted player.");
    $("status").textContent = S.nets.length ? `${S.nets.length} network${S.nets.length > 1 ? "s" : ""} ready` : "";
    pickNet();
    if (started) { if (S.mode === "watch") newGame(); else menu(); }
  }

  function pickNet() {
    const i = Number($("stage").value);
    S.net = i >= 0 ? S.nets[i] : null;
    $("aiName").textContent = S.net ? "AI: " + S.net.name : "Scripted player";
    S.info = null;
  }

  function showBanner(t) { const b = $("banner"); b.textContent = t; b.hidden = false; }

  // The AI's next move, worked out as soon as the board changes, so a game step never waits for the network
  // (waiting inside a step is what made the paddle and the ball jump back and forth).
  function decide() {
    const board = S.ai, token = S.token;
    S.decision = null;
    if (!board || board.over) { S.decision = { token, move: 0 }; return; }
    if (!S.net) {                                      // without a network: follow the ball
      const d = board.bx - board.px;
      S.info = null;
      S.decision = { token, move: d < -1 ? -1 : d > 1 ? 1 : 0 };
      return;
    }
    const net = S.net, obs = board.observe();
    const x = new ort.Tensor("float32", obs, [1, C.FRAMES, C.SCREEN, C.SCREEN]);
    net.session.run({ [net.input]: x }).then((out) => {
      if (token !== S.token || board !== S.ai) return;  // a new game started meanwhile
      const logits = Array.from(out[net.output].data).slice(0, 3);
      let best = 0;
      logits.forEach((v, i) => { if (v > logits[best]) best = i; });
      const mx = Math.max(...logits), e = logits.map((v) => Math.exp(v - mx)), z = e.reduce((p, q) => p + q, 0);
      S.info = { action: best, probs: e.map((v) => v / z) };
      S.decision = { token, move: MOVES[best] };
    }).catch((err) => {
      showBanner("The network failed: " + (err.message || err));
      S.phase = "over";
    });
  }

  // your move: the arrow keys, or toward the pointer (without overshooting it)
  function yourMove() {
    let m = 0;
    if (S.keys.left !== S.keys.right) m = S.keys.left ? -1 : 1;
    else if (S.target != null) m = clamp((S.target - S.you.px) / (C.PADDLE_SPEED * C.DT), -1, 1);
    return Math.round(m * 10) / 10;
  }

  // ---------------------------------------------------------------- the game
  const snap = (b) => ({ px: b.px, bx: b.bx, by: b.by });

  function newGame() {
    S.token += 1;
    const seed = (Math.random() * 2 ** 31) | 0;          // both boards get the same serves
    S.you = new Board(seeded(seed));
    S.ai = new Board(seeded(seed));
    S.prevYou = snap(S.you);
    S.prevAi = snap(S.ai);
    S.sparks = [];
    S.acc = 0;
    S.target = null;
    S.info = null;
    S.phase = "live";
    S.paused = false;
    setPauseButton();
    hideOverlay();
    updateStats();
    decide();
  }

  // one decision (1/15 s) for both boards
  function tick() {
    const race = S.mode === "race";
    const aiAct = S.decision.move;
    if (race && !S.you.over) {
      S.prevYou = snap(S.you);
      effects(S.you.step(yourMove()), "you", true);
    }
    if (!S.ai.over) {
      S.prevAi = snap(S.ai);
      effects(S.ai.step(aiAct), "ai", !race);
    }
    decide();
    updateStats();
    if (race) {
      const y = S.you, a = S.ai;
      if (y.over && (a.over || a.score > y.score)) endRace();
    } else if (S.ai.over && !S.restartAt) {
      S.restartAt = performance.now() + 2500;
      showOverlay(`<div class="card"><h2>Game over</h2><div class="final"><span class="a">${S.ai.score}</span></div>
        <p>bricks with 3 balls. A new game starts in a moment.</p></div>`, false);
    }
  }

  function effects(ev, who, loud) {
    for (const [r, c] of ev.bricks) {
      for (let i = 0; i < 6; i++) {
        S.sparks.push({ who, x: c * C.BRICK_W + 2.5, y: C.BRICK_TOP + r * C.BRICK_H + 1, vx: (Math.random() - 0.5) * 30,
          vy: (Math.random() - 0.2) * 25, life: 0.5, color: COLORS[r] });
      }
      if (loud) sfx("brick", r);
    }
    if (loud && ev.paddle) sfx("paddle");
    if (loud && ev.lost) sfx("lost");
  }

  function endRace() {
    S.phase = "over";
    const y = S.you.score, a = S.ai.score;
    const title = y > a ? "You win!" : y < a ? "The AI wins" : "A tie";
    const text = y > a ? "You broke more bricks than the network. Try a stronger one?"
      : "It learned this from pixels alone. Another round?";
    setTimeout(() => {
      showOverlay(`<div class="card"><h2>${title}</h2>
        <div class="final"><span class="y">${y}</span> : <span class="a">${a}</span></div>
        <p>${text}</p><button class="btn primary" id="again">Play again</button></div>`);
    }, 600);
  }

  function updateStats() {
    const dots = (n) => "●".repeat(Math.max(0, n)) + "○".repeat(Math.max(0, C.LIVES - n));
    const bricks = (n) => `${n} ${n === 1 ? "brick" : "bricks"}`;
    $("youScore").textContent = bricks(S.you ? S.you.score : 0);
    $("aiScore").textContent = bricks(S.ai ? S.ai.score : 0);
    $("youLives").textContent = dots(S.you ? S.you.lives : C.LIVES);
    $("aiLives").textContent = dots(S.ai ? S.ai.lives : C.LIVES);
  }

  function showOverlay(html, focus = true) {
    const o = $("overlay");
    o.innerHTML = html;
    o.classList.add("on");
    const b = o.querySelector("#again, #start");
    if (b) {
      b.addEventListener("click", () => { unlockAudio(); window.focus(); newGame(); });
      if (focus) b.focus({ preventScroll: true });
    }
  }
  function hideOverlay() { $("overlay").classList.remove("on"); S.restartAt = 0; }

  function menu() {
    S.token += 1;
    S.phase = "menu";
    S.you = new Board(seeded(1));
    S.ai = new Board(seeded(1));
    S.prevYou = snap(S.you);
    S.prevAi = snap(S.ai);
    S.info = null;
    updateStats();
    showOverlay(`<div class="card"><h2>Race the network</h2>
      <p>You both get the same bricks, the same serves and 3 balls each. Whoever breaks more bricks wins.</p>
      <button class="btn primary" id="start">Start</button></div>`, false);
  }

  // ---------------------------------------------------------------- drawing
  const boards = { you: $("youCanvas"), ai: $("aiCanvas") };
  // The board's size is set here in pixels: the box as a square, and the canvas's bitmap to match.
  // Drawing then uses board units (48 x 48) stretched to whatever the bitmap really is, so the picture
  // always fills the board even in a browser that doesn't apply the bitmap's height.
  function fit(cv) {
    const box = cv.parentElement, W = box.clientWidth, d = Math.min(window.devicePixelRatio || 1, 2);
    if (!W) return false;
    if (cv.dataset.css !== String(W)) {
      cv.dataset.css = String(W);
      cv.style.width = cv.style.height = W + "px";
      box.style.height = W + "px";
    }
    const w = String(Math.max(1, Math.round(W * d)));
    if (cv.getAttribute("width") !== w) cv.setAttribute("width", w);
    if (cv.getAttribute("height") !== w) cv.setAttribute("height", w);
    return true;
  }

  let checked = false;
  function selfCheck(cv) {                // notes a display problem at the bottom of the page, if there is one
    if (checked || !cv.clientWidth) return;
    checked = true;
    const r = cv.getBoundingClientRect();
    if (Math.abs(r.width - r.height) > 2 || Math.abs(cv.width - cv.height) > 2) {
      $("diag").textContent = `Display note: board ${Math.round(r.width)}×${Math.round(r.height)}, canvas ` +
        `${cv.width}×${cv.height}, pixel ratio ${window.devicePixelRatio} (adjusted automatically)`;
    }
  }

  function drawBoard(cv, b, prev, alpha, who) {
    if (!fit(cv)) return;
    const g = cv.getContext("2d"), sx = cv.width / C.SCREEN, sy = cv.height / C.SCREEN;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, cv.width, cv.height);
    g.setTransform(sx, 0, 0, sy, 0, 0);                  // from here on: board units, 0..48 both ways
    g.fillStyle = "rgba(255,255,255,0.035)";            // a faint pixel grid: the network's 48 x 48 screen
    for (let i = 0; i < C.SCREEN; i += 2) g.fillRect(i, 0, 1, C.SCREEN);
    if (!b) return;
    for (let r = 0; r < C.BRICK_ROWS; r++) for (let c = 0; c < C.BRICK_COLS; c++) {
      if (!b.bricks[r][c]) continue;
      const x = c * C.BRICK_W, y = C.BRICK_TOP + r * C.BRICK_H;
      g.fillStyle = COLORS[r];
      roundRect(g, x + 0.1, y, C.BRICK_W - 1, C.BRICK_H - 1, 0.5);
      g.fillStyle = "rgba(255,255,255,0.22)";
      g.fillRect(x + 0.4, y + 0.25, C.BRICK_W - 1.8, 0.35);
    }
    for (const s of S.sparks) {
      if (s.who !== who) continue;
      g.globalAlpha = clamp(s.life * 2, 0, 1);
      g.fillStyle = s.color;
      g.fillRect(s.x, s.y, 0.7, 0.7);
    }
    g.globalAlpha = 1;
    const lerp = (p, q) => p + (q - p) * alpha;           // smooth motion between two decisions
    const px = lerp(prev.px, b.px);
    g.fillStyle = who === "you" ? "#ff8a6e" : "#7fb8f0";
    roundRect(g, px - C.PADDLE_W / 2, C.PADDLE_Y, C.PADDLE_W, 2, 1);
    if (!b.over) {
      const jumped = Math.abs(b.by - prev.by) > 6;
      const bx = jumped ? b.bx : lerp(prev.bx, b.bx), by = jumped ? b.by : lerp(prev.by, b.by);
      g.fillStyle = "#ffffff";
      g.shadowColor = "rgba(255,255,255,0.8)";
      g.shadowBlur = sx * 1.5;                           // shadows are measured in bitmap pixels
      g.beginPath();
      g.arc(bx, by, 1.05, 0, Math.PI * 2);
      g.fill();
      g.shadowBlur = 0;
    } else {
      g.setTransform(1, 0, 0, 1, 0, 0);                  // text in bitmap pixels
      g.fillStyle = "rgba(255,255,255,0.75)";
      g.font = `700 ${Math.round(sx * 4)}px ui-rounded, system-ui, sans-serif`;
      g.textAlign = "center";
      g.fillText("Out of balls", cv.width / 2, cv.height * 0.62);
    }
    g.setTransform(1, 0, 0, 1, 0, 0);
    selfCheck(cv);
  }

  function roundRect(g, x, y, w, h, r) {
    g.beginPath();
    g.moveTo(x + r, y);
    g.arcTo(x + w, y, x + w, y + h, r);
    g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r);
    g.arcTo(x, y, x + w, y, r);
    g.closePath();
    g.fill();
  }

  // the AI's input: its two screens, exactly the pixels the network gets
  function drawSees() {
    const b = S.ai;
    if (!b) return;
    ["f0", "f1"].forEach((id, i) => {
      const g = $(id).getContext("2d"), img = g.createImageData(C.SCREEN, C.SCREEN), f = b.frames[i];
      for (let p = 0; p < f.length; p++) {
        img.data[p * 4] = img.data[p * 4 + 1] = img.data[p * 4 + 2] = f[p];
        img.data[p * 4 + 3] = 255;
      }
      g.putImageData(img, 0, 0);
    });
    const pr = S.info ? S.info.probs : null;
    $("pStay").style.width = pr ? `${pr[0] * 100}%` : "0";
    $("pLeft").style.width = pr ? `${pr[1] * 100}%` : "0";
    $("pRight").style.width = pr ? `${pr[2] * 100}%` : "0";
  }

  // ---------------------------------------------------------------- the main loop
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (S.phase === "live" && !S.paused) {
      S.acc = Math.min(S.acc + dt, 3 * C.DT);
      while (S.phase === "live" && S.acc >= C.DT) {
        const d = S.decision;
        if (!d || d.token !== S.token) { S.acc = C.DT; break; }   // the network is still thinking: hold still
        S.acc -= C.DT;
        tick();
      }
      for (const s of S.sparks) { s.x += s.vx * dt; s.y += s.vy * dt; s.vy += 60 * dt; s.life -= dt; }
      S.sparks = S.sparks.filter((s) => s.life > 0);
      if (S.restartAt && now > S.restartAt) newGame();
    }
    const alpha = S.phase === "live" && !S.paused ? clamp(S.acc / C.DT, 0, 1) : 1;
    if (S.mode === "race") drawBoard(boards.you, S.you, S.prevYou, alpha, "you");
    drawBoard(boards.ai, S.ai, S.prevAi, alpha, "ai");
    drawSees();
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------- input
  const arena = $("arena");
  function aim(e) {
    if (S.mode !== "race") return;
    const r = boards.you.getBoundingClientRect();
    S.target = ((e.clientX - r.left) / r.width) * C.SCREEN;
  }
  arena.addEventListener("pointermove", aim);
  arena.addEventListener("pointerdown", (e) => {
    window.focus();                                       // so the arrow keys reach the game inside Streamlit
    if (e.target.closest(".overlay.on")) return;
    aim(e);
    try { arena.setPointerCapture(e.pointerId); } catch (_) {}
    unlockAudio();
  });
  const keyName = (e) => (e.key === "ArrowLeft" || e.key === "a" || e.key === "A" ? "left"
    : e.key === "ArrowRight" || e.key === "d" || e.key === "D" ? "right" : null);
  document.addEventListener("keydown", (e) => {
    const k = keyName(e);
    if (k && S.mode === "race") { S.keys[k] = true; S.target = null; e.preventDefault(); }
    if ((e.key === "p" || e.key === "P") && S.phase === "live") { S.paused = !S.paused; setPauseButton(); }
  });
  document.addEventListener("keyup", (e) => { const k = keyName(e); if (k) S.keys[k] = false; });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && S.phase === "live" && S.mode === "race") { S.paused = true; setPauseButton(); }
  });

  // ---------------------------------------------------------------- sound (made on the fly)
  let audio = null;
  function unlockAudio() {
    if (!S.sound) return;
    try {
      if (!audio) audio = new (window.AudioContext || window.webkitAudioContext)();
      if (audio.state === "suspended") audio.resume();
    } catch (_) { audio = null; }
  }
  function sfx(kind, v = 0) {
    if (!S.sound || !audio || audio.state !== "running") return;
    const t = audio.currentTime, o = audio.createOscillator(), g = audio.createGain();
    o.connect(g); g.connect(audio.destination);
    if (kind === "brick") {
      o.type = "square"; o.frequency.setValueAtTime(880 - v * 90, t);
      g.gain.setValueAtTime(0.05, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.07);
      o.start(t); o.stop(t + 0.08);
    } else if (kind === "paddle") {
      o.type = "triangle"; o.frequency.setValueAtTime(300, t);
      g.gain.setValueAtTime(0.12, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.06);
      o.start(t); o.stop(t + 0.07);
    } else {
      o.type = "sawtooth"; o.frequency.setValueAtTime(220, t); o.frequency.exponentialRampToValueAtTime(70, t + 0.35);
      g.gain.setValueAtTime(0.08, t); g.gain.exponentialRampToValueAtTime(0.001, t + 0.4);
      o.start(t); o.stop(t + 0.42);
    }
  }

  // ---------------------------------------------------------------- controls
  function setMode(mode) {
    S.mode = mode;
    document.querySelectorAll("#modes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
    arena.classList.toggle("watch", mode === "watch");
    const touch = window.matchMedia("(pointer: coarse)").matches;
    $("hint").textContent = mode === "watch"
      ? "The network plays on its own. Switch between the networks to see how its play changed as it learned."
      : touch ? "Slide your finger along the boards to move your paddle. Whoever breaks more bricks with 3 balls wins."
      : "Move your paddle with the mouse, or click the board and use the arrow keys. Same bricks, same serves: whoever breaks more bricks with 3 balls wins.";
    if (mode === "watch") newGame(); else menu();
  }
  document.querySelectorAll("#modes button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("restart").addEventListener("click", () => { unlockAudio(); newGame(); });
  $("stage").addEventListener("change", () => { pickNet(); if (S.phase !== "menu") newGame(); });
  function setPauseButton() {
    $("pause").textContent = S.paused ? "Resume" : "Pause";
    $("pause").setAttribute("aria-pressed", String(S.paused));
  }
  $("pause").addEventListener("click", () => { if (S.phase === "live") { S.paused = !S.paused; setPauseButton(); } });
  $("sound").addEventListener("click", () => {
    S.sound = !S.sound;
    $("sound").setAttribute("aria-pressed", String(S.sound));
    $("sound").textContent = S.sound ? "🔊" : "🔈";
    if (S.sound) unlockAudio();
  });

  window.BreakoutApp = S;               // for testing
})();
