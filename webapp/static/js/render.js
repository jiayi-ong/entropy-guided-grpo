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

/** The facts list for one animal, with the surprising rows highlighted. */
function factsBox(animal, column) {
  const box = el("div", `facts ${column < 2 ? "to-right" : "to-left"}`);
  box.append(el("b", "", animal.name), " ", el("span", "source", "(UCI Zoo table)"));
  const table = el("table");
  for (const fact of animal.facts) {
    const row = el("tr", fact.surprising ? "odd" : "");
    row.append(el("td", "", fact.label), el("td", "", String(fact.value)));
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
    if (openFacts === animal.index) card.append(factsBox(animal, i % 4));
    grid.append(card);
  });
}
