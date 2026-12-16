// Building the page from the API's answers. Text always goes in with textContent, never as
// HTML, so nothing from the data can run as code.

/** Make an element with an optional class and text. */
export function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== "") node.textContent = text;
  return node;
}

/** Show exactly one of the page's views. */
export function showView(id) {
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== id;
}

export function showError(message) {
  const box = document.getElementById("error");
  box.textContent = message;
  box.hidden = false;
}

export function hideError() {
  document.getElementById("error").hidden = true;
}

/** Fill the opponent drop-down and keep the description under it in step. */
export function renderOpponents(opponents, selectedId) {
  const select = document.getElementById("opponent");
  const description = document.getElementById("opponent-description");
  select.replaceChildren();
  for (const opponent of opponents) {
    const option = el("option", "", opponent.label);
    option.value = opponent.id;
    select.append(option);
  }
  if (opponents.some((o) => o.id === selectedId)) select.value = selectedId;
  const describe = () => {
    const chosen = opponents.find((o) => o.id === select.value);
    description.textContent = chosen ? chosen.description : "";
  };
  select.onchange = describe;
  describe();
}

/** The moves bar colour for move i (1-based): pink to 10, orange to 15, red to 20. */
function urgency(i, maxMoves) {
  const share = i / maxMoves;
  return share <= 0.5 ? "p" : share <= 0.75 ? "o" : "r";
}

export function formatClock(milliseconds) {
  const seconds = Math.max(0, Math.floor(milliseconds / 1000));
  const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
  const ss = String(seconds % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

/** The tracker row: moves, the information statistics (if sent) and who you play. */
export function renderTracker(game, state) {
  document.getElementById("moves-used").textContent = String(state.moves_used);
  document.getElementById("max-moves").textContent = String(game.max_moves);
  const bar = document.getElementById("move-bar");
  bar.replaceChildren();
  for (let i = 1; i <= game.max_moves; i += 1) {
    const colour = urgency(i, game.max_moves);
    bar.append(el("span", i <= state.moves_used ? colour : `e${colour}`));
  }
  const stats = document.getElementById("stats");
  stats.hidden = state.tracker === null;
  if (state.tracker !== null) {
    const t = state.tracker;
    const startBits = Math.log2(game.animals.length);
    document.getElementById("bits-left").textContent = `${t.bits_left.toFixed(1)} bits`;
    document.getElementById("animals-left").textContent =
      t.animals_left === 1 ? "1 animal" : `${t.animals_left} animals`;
    document.getElementById("uncertainty-fill").style.width = `${(100 * t.bits_left) / startBits}%`;
    const last = document.getElementById("last-question");
    last.replaceChildren();
    if (t.last_actual !== null) {
      last.append(`Last move: +${t.last_actual.toFixed(2)} bits`, el("br"));
      last.append(`(expected +${t.last_expected.toFixed(2)})`);
    } else {
      last.textContent = "Each question can win up to 1 bit.";
    }
  }
  document.getElementById("timer").hidden = !game.settings.show_timer;
  document.getElementById("vs").textContent = `vs ${game.opponent.label.toLowerCase()}`;
}

/** The answer each question got, from the moves and answers so far (repeats keep the first). */
function answersByQuestion(moves, answers) {
  const found = new Map();
  moves.forEach((move, i) => {
    if (move.ask !== undefined && !found.has(move.ask)) found.set(move.ask, answers[i]);
  });
  return found;
}

/** The question buttons, in their three groups. Questions are never greyed out. */
export function renderQuestions(game, state, moves, onAsk) {
  const answers = answersByQuestion(moves, state.answers);
  const groups = { body: "q-body", life: "q-life", legs: "q-legs" };
  for (const id of Object.values(groups)) document.getElementById(id).replaceChildren();
  for (const question of game.questions) {
    const button = el("button", "q");
    button.type = "button";
    button.title = question.definition;
    button.disabled = state.done;
    button.append(el("span", "", question.label));
    const answer = answers.get(question.index);
    if (answer !== undefined) button.append(el("span", `ans ${answer === "yes" ? "yes" : "no"}`, answer));
    button.onclick = () => onAsk(question.index);
    document.getElementById(groups[question.group]).append(button);
  }
}

/**
 * Phones only (CSS hides it on wide screens): the last answer and a link to the Animals tab,
 * at the bottom of the Ask panel, until the next move. A guess ends the game, so in a game
 * still going the last move was a question. Without greying there is no one to see as out,
 * so the link is hidden.
 */
export function renderNudge(state) {
  const nudge = document.getElementById("nudge");
  nudge.hidden = state.done || state.answers.length === 0;
  if (nudge.hidden) return;
  const answer = state.answers[state.answers.length - 1];
  const n = state.tracker === null ? null : state.tracker.animals_left;
  const left = n === null ? "" : ` — ${n} ${n === 1 ? "animal" : "animals"} left`;
  document.getElementById("nudge-answer").textContent = `${answer[0].toUpperCase()}${answer.slice(1)}${left}`;
  document.getElementById("nudge-hint").hidden = state.remaining === null;
  nudge.classList.toggle("warn", answer === "already asked");
}

/**
 * The facts for the animal at grid position i, as a four-column table: the first half of the
 * facts on the left, the second half on the right, surprising facts highlighted. On wide
 * screens the box opens below the cards in the top half of the grid and above the others,
 * lined up with the card's outer edge, so it stays inside the grid.
 */
function factsBox(animal, i, count, onClose) {
  const rows = Math.ceil(count / 4);
  const box = el("div", `facts ${i % 4 < 2 ? "left" : "right"} ${Math.floor(i / 4) < rows / 2 ? "down" : "up"}`);
  const close = el("button", "facts-close", "×");
  close.type = "button";
  close.setAttribute("aria-label", "Close the facts");
  close.onclick = onClose;
  box.append(close, el("b", "", animal.name), " ", el("span", "source", "(UCI Zoo table)"));
  const table = el("table");
  const half = Math.ceil(animal.facts.length / 2);
  for (let k = 0; k < half; k += 1) {
    const row = el("tr");
    for (const [fact, mid] of [[animal.facts[k], false], [animal.facts[k + half], true]]) {
      if (fact === undefined) continue;
      const odd = fact.surprising ? " odd" : "";
      row.append(el("td", `k${mid ? " mid" : ""}${odd}`, fact.label), el("td", `v${odd}`, String(fact.value)));
    }
    table.append(row);
  }
  box.append(table);
  return box;
}

/** The animal cards. Ruled-out animals are greyed (if the server sends who is left). */
export function renderAnimals(game, state, openFacts, onGuess, onFacts) {
  const grid = document.getElementById("animal-grid");
  grid.replaceChildren();
  const left = state.remaining === null ? null : new Set(state.remaining);
  game.animals.forEach((animal, i) => {
    const out = left !== null && !left.has(animal.index);
    const locked = state.done || (out && !game.settings.ruled_out_clickable);
    const card = el("div", `animal tint-${i % 3}${out ? " out" : ""}${locked ? " locked" : ""}`);
    const pick = el("button", "pick");
    pick.type = "button";
    pick.disabled = locked;
    pick.setAttribute("aria-label", `Guess ${animal.name}`);
    const wrap = el("span", "icon-wrap");
    const img = el("img");
    img.src = animal.icon;
    img.alt = "";
    wrap.append(img);
    pick.append(wrap, el("span", "name", animal.name));
    pick.onclick = () => onGuess(animal);
    const toggle = el("button", "facts-toggle", openFacts === animal.index ? "facts ▴" : "facts ▾");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", String(openFacts === animal.index));
    toggle.onclick = () => onFacts(animal.index);
    card.append(pick, toggle);
    if (openFacts === animal.index) {
      card.append(factsBox(animal, i, game.animals.length, () => onFacts(animal.index)));
    }
    grid.append(card);
  });
}

/** "Won · 6 moves" or "Lost · 20 moves". */
function sideLine(side) {
  return `${side.won ? "Won" : "Lost"} · ${side.moves} ${side.moves === 1 ? "move" : "moves"}`;
}

/** The result pop-up: the answer, both results and who did better. */
export function renderResult(game, result) {
  const icon = document.getElementById("result-icon");
  icon.src = result.answer.icon;
  document.getElementById("result-message").textContent = result.message;
  const answer = document.getElementById("result-answer");
  answer.replaceChildren("It was the ", el("b", "", result.answer.name), ".");
  document.getElementById("result-player").textContent = sideLine(result.player);
  document.getElementById("result-opponent-name").textContent = game.opponent.label;
  document.getElementById("result-opponent").textContent = sideLine(result.opponent);
  document.getElementById("result-verdict").textContent = result.verdict_text;
}

function plural(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

/** One sentence on a game: result, information gained and wasted moves. */
function summaryText(side, time) {
  const s = side.summary;
  const parts = [`${s.won ? "Won in" : "Lost after"} ${plural(s.moves, "move", "moves")}${time ? ` · ${time}` : ""}.`];
  parts.push(`Total information: ${s.total_bits.toFixed(1)} bits.`);
  const noOne = side.rows.filter((r) => r.flag === "ruled out no one").length;
  const repeats = side.rows.filter((r) => r.flag === "already asked").length;
  const unreadable = side.rows.filter((r) => r.answer === "no answer").length;
  if (noOne + repeats + unreadable === 0) parts.push("Every question ruled out at least one animal.");
  if (noOne) parts.push(`${plural(noOne, "question", "questions")} ruled out no one.`);
  if (repeats) parts.push(`${plural(repeats, "question was", "questions were")} asked again.`);
  if (unreadable) parts.push(`${plural(unreadable, "reply was", "replies were")} unreadable.`);
  return parts.join(" ");
}

function cell(text, className = "") {
  return el("td", className, text);
}

/** One side's log: a heading, a one-line summary and a row per move. */
function logTable(section, title, side, time) {
  section.replaceChildren(el("h2", "", title), el("p", "summary", summaryText(side, time)));
  const table = el("table");
  const head = el("tr");
  for (const [label, className] of [["#", ""], ["Question", ""], ["Ans.", ""], ["Animals left", "n"],
    ["Expected", "n"], ["Actual", "n"], ["Best", "n col-best"]]) {
    head.append(el("th", className, label));
  }
  table.append(head);
  for (const row of side.rows) {
    const guess = row.text.startsWith("Guess:");
    const tr = el("tr", row.flag ? "waste" : guess ? "guess" : "");
    const question = cell(row.text);
    if (row.flag) question.append(el("span", "flag", row.flag));
    const answer = guess ? (row.answer === "right!" ? "✔" : "✘") : row.answer;
    const number = (value) => (value === null ? "" : value.toFixed(2));
    tr.append(
      cell(String(row.move)),
      question,
      cell(answer),
      cell(guess ? "—" : `${row.before} → ${row.after}`, "n"),
      cell(guess ? "" : number(row.expected), "n"),
      cell(guess ? "" : number(row.actual), "n"),
      cell(guess ? "" : number(row.best), "n col-best"),
    );
    table.append(tr);
  }
  section.append(table);
}

/**
 * The details page: who did better (the result pop-up's verdict: finding the animal is not
 * enough if the opponent found it in fewer moves), then the opponent's log on the left and
 * the player's on the right.
 */
export function renderDetails(game, result, playerTime) {
  document.getElementById("details-outcome").textContent = result.verdict_text;
  logTable(document.getElementById("log-opponent"), `${game.opponent.label}'s game`, result.opponent, "");
  logTable(document.getElementById("log-player"), "Your game", result.player, playerTime);
}

let toastTimer = null;

/** A short message at the bottom of the screen, for two seconds (wide screens only, see CSS). */
export function showToast(text) {
  const toast = document.getElementById("toast");
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 2000);
}

/** "2 min 03 s" for the details page. */
export function formatDuration(milliseconds) {
  const seconds = Math.max(0, Math.round(milliseconds / 1000));
  const minutes = Math.floor(seconds / 60);
  const rest = String(seconds % 60).padStart(2, "0");
  return minutes ? `${minutes} min ${rest} s` : `${seconds % 60} s`;
}
