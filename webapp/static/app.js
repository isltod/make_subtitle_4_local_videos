"use strict";
const $ = (id) => document.getElementById(id);

// Builds an element. Text always goes in as text, never as markup.
function h(tag, props = {}, ...kids) {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...kids.filter((k) => k !== null && k !== undefined && k !== false));
  return el;
}

async function api(method, path, body) {
  let res;
  try {
    res = await fetch("/api/" + path, {
      method,
      headers: { "X-Workbench": "1", ...(body !== undefined && { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw Object.assign(new Error("프로그램에 연결하지 못했어요. 꺼져 있는지 확인해 주세요."), { offline: true });
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === "string" ? data.detail : "처리하지 못했어요. 다시 시도해 주세요.");
  return data;
}

let toastTimer;
function toast(text) {
  $("toast").textContent = text;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 5000);
}

// Runs a server action from a button, then refreshes the list at once.
async function act(fn) {
  try {
    await fn();
  } catch (e) {
    toast(e.message);
  }
  await refresh();
}

function ask(text, yes) {
  const box = $("confirm");
  $("confirm-text").textContent = text;
  $("confirm-yes").textContent = yes;
  box.returnValue = "";
  box.showModal();
  return new Promise((done) => box.addEventListener("close", () => done(box.returnValue === "yes"), { once: true }));
}
$("confirm-yes").onclick = () => $("confirm").close("yes");
$("confirm-no").onclick = () => $("confirm").close("");

function duration(sec) {
  const min = Math.round(sec / 60);
  if (sec < 60) return `${Math.max(1, Math.round(sec))}초`;
  return min < 60 ? `${min}분` : `${Math.floor(min / 60)}시간${min % 60 ? ` ${min % 60}분` : ""}`;
}
const size = (bytes) => (bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)}GB` : `${Math.max(1, Math.round(bytes / 1e6))}MB`);

/* ------------------------------------------------------------ list */
let info = null;
let state = null;
const drawn = new Map(); // job id -> {key, el}

const button = (label, onclick, className = "") => h("button", { textContent: label, onclick, className });
const openEditor = (job) => () => (location.hash = `#/edit/${job.id}`);
const startJob = (job) => () => act(() => api("POST", "start", { id: job.id }));
const removeButton = (job) => button("목록에서 빼기", () => act(() => api("DELETE", `jobs/${job.id}`)), "quiet");

function runningCard(job) {
  const slow = state.uses_gpu && job.device === "cpu";
  const fill = h("i");
  fill.style.width = `${job.percent}%`;
  const bar = h("div", { className: "bar", role: "progressbar", ariaLabel: "진행률", ariaValueNow: String(Math.round(job.percent)), ariaValueMin: "0", ariaValueMax: "100" }, fill);
  const saved = job.saved_minutes ? `${Math.floor(job.saved_minutes)}분까지 번역해 저장했어요` : "";
  return h("section", { className: "now" },
    h("div", { className: "head" },
      h("div", {}, h("p", { className: "name", textContent: job.name }), h("p", { className: "muted", textContent: job.folder })),
      h("p", { className: "pct", textContent: `${Math.floor(job.percent)}%` })),
    bar,
    slow && h("p", { className: "bad", textContent: "GPU를 쓰지 못해 CPU로 진행하고 있어요. 많이 느릴 수 있어요." }),
    h("div", { className: "foot" },
      h("p", {},
        job.stopping ? "멈추는 중이에요. 지금까지 인식한 대사를 번역해 저장하고 있어요." : job.message,
        h("br"),
        h("span", { className: "muted", textContent: [job.eta !== null && !job.stopping && `약 ${duration(job.eta)} 남음`, saved].filter(Boolean).join(" · ") })),
      job.saved_minutes && button("지금까지 자막 보기", openEditor(job)),
      !job.stopping && button("여기까지 정리하고 멈추기", () => act(() => api("POST", "stop")))));
}

function sourcePicker(job) {
  const pick = h("select", { ariaLabel: `${job.name} 자막을 만드는 방법` },
    h("option", { value: "1", textContent: `옆에 있는 자막을 번역 (${job.found_subtitle})` }),
    h("option", { value: "", textContent: "음성을 듣고 새로 만들기" }));
  pick.value = job.use_found ? "1" : "";
  pick.onchange = () => act(() => api("PUT", `jobs/${job.id}/source`, { use_found: pick.value === "1" }));
  return pick;
}

async function redo(job) {
  if (await ask(`${job.name}의 한국어 자막을 처음부터 다시 만들까요? 지금 자막은 고친 내용까지 새 자막으로 바뀌고 되돌릴 수 없어요.`, "다시 만들기")) startJob(job)();
}

function jobRow(job) {
  const lines = [h("p", { className: "name", textContent: job.name }), h("p", { className: "muted", textContent: job.folder })];
  const acts = [];
  const note = (text, bad) => lines.push(h("p", { className: bad ? "bad" : "muted", textContent: text }));

  if (job.status === "waiting") {
    note(["대기 중", job.note].filter(Boolean).join(" · "));
    acts.push(button(state.running ? "다음 차례로" : "이것부터 시작", startJob(job)));
  } else if (job.status === "paused") {
    note([`${job.done_minutes.toFixed(1)}분까지 인식하고 멈춤`, job.note].filter(Boolean).join(" · "));
    acts.push(button("이어하기", startJob(job)));
    if (job.note) acts.push(button("지금까지 자막 보기", openEditor(job)));
  } else if (job.status === "failed") {
    note(`만들지 못했어요. ${job.note}`, true);
    acts.push(button("다시 시도", startJob(job)));
  } else {
    note(["완료", `${job.lines.toLocaleString()}줄`, job.elapsed ? `${duration(job.elapsed)} 걸림` : job.note].filter(Boolean).join(" · "));
    if (job.untranslated > job.lines / 2) note("대부분 번역되지 않았어요. API 키나 하루 사용량을 확인한 뒤 다시 만들어 주세요.", true);
    else if (job.untranslated) note(`한글이 없는 줄이 ${job.untranslated}개 있어요. 확인해 보세요.`);
    acts.push(button("자막 확인·수정", openEditor(job)), button("폴더 열기", () => act(() => api("POST", `jobs/${job.id}/reveal`))),
      button("다시 만들기", () => redo(job), "quiet"));
  }
  if (job.found_subtitle && (job.status === "waiting" || job.status === "failed")) lines.push(sourcePicker(job));
  acts.push(removeButton(job));
  return h("article", { className: "job" }, h("div", {}, ...lines), h("div", { className: "acts" }, ...acts));
}

function drawJobs() {
  const box = $("jobs");
  const order = [...state.jobs.filter((j) => j.status === "running"), ...state.jobs.filter((j) => j.status !== "running")];
  const seen = new Set();
  order.forEach((job, i) => {
    seen.add(job.id);
    const key = JSON.stringify([job, state.uses_gpu, state.running]);
    let item = drawn.get(job.id);
    if (!item || item.key !== key) {
      const el = job.status === "running" ? runningCard(job) : jobRow(job);
      const focused = item?.el.contains(document.activeElement) ? document.activeElement.textContent : null;
      item?.el.replaceWith(el);
      if (focused) [...el.querySelectorAll("button")].find((b) => b.textContent === focused)?.focus(); // keep keyboard position
      drawn.set(job.id, (item = { key, el }));
    }
    if (box.children[i] !== item.el) box.insertBefore(item.el, box.children[i] || null);
  });
  for (const [id, item] of drawn) if (!seen.has(id)) { item.el.remove(); drawn.delete(id); }
}

function draw() {
  drawJobs();
  const { jobs, prep, missing } = state;
  const todo = jobs.filter((j) => j.status === "waiting" || j.status === "paused").length;
  const running = jobs.find((j) => j.status === "running");
  $("empty").hidden = jobs.length > 0;
  $("clear-done").hidden = !jobs.some((j) => j.status === "done");
  $("start").disabled = state.running || state.stopping || prep.running || !todo || !state.key;
  $("start").textContent = state.running ? "진행 중" : todo ? `${todo}개 시작` : "시작";
  document.title = running ? `${Math.floor(running.percent)}% ${running.name}` : "자막 작업 화면";
  $("hardware").textContent = state.uses_gpu ? `${info.hardware.name} 사용` : info.hardware.gpu ? "CPU로 실행 (설정에서 선택함)" : "NVIDIA GPU가 없어 CPU로 실행";

  const bytes = missing.model + missing.gpu;
  const needFiles = prep.running || (bytes > 0 && !state.running) || Boolean(prep.error);
  $("setup").hidden = Boolean(state.key) && !needFiles;
  $("setup-key").hidden = Boolean(state.key);
  $("setup-files").hidden = !needFiles;
  $("setup-files-text").textContent = prep.running ? prep.message
    : `음성 인식 모델${missing.gpu ? "과 GPU 가속 파일" : ""} ${size(bytes)}를 받아요. 처음 한 번만 필요하고, 끊겨도 이어서 받아요. 받지 않고 시작하면 첫 영상을 처리할 때 받아요.`;
  $("setup-bar").hidden = !prep.running;
  $("setup-bar").firstElementChild.style.width = `${prep.fraction * 100}%`;
  $("setup-error").hidden = !prep.error;
  $("setup-error").textContent = prep.error;
  $("setup-download").textContent = prep.running ? "멈추기" : prep.error ? "다시 받기" : "내려받기";

  for (const el of document.querySelectorAll("[data-setting]")) {
    if (el === document.activeElement) continue; // do not overwrite what is being typed
    const value = state.settings[settingName(el)];
    if (el.type === "checkbox") el.checked = value;
    else el.value = value;
  }
  $("key-state").textContent = state.key ? `연결됨 (끝자리 ${state.key})` : "연결 안 됨";
  $("preset-help").textContent = PRESET_HELP[state.settings[info.preset_key]] || "";
}

let timer;
async function refresh() {
  clearTimeout(timer);
  try {
    info ??= await loadInfo();
    state = await api("GET", "state");
    $("offline").hidden = true;
    draw();
  } catch (e) {
    if (e.offline) $("offline").hidden = false;
    else console.error(e);
  }
  clearTimeout(timer);
  timer = setTimeout(refresh, document.hidden ? 5000 : 1000);
}
document.addEventListener("visibilitychange", () => document.hidden || refresh());

async function added(request) {
  try {
    const r = await request;
    if (r.cancelled) return;
    if (!r.found) toast("폴더에 영상이 없어요. 하위 폴더에 있다면 '하위 폴더 포함'을 켜고 다시 추가해 주세요.");
    else if (!r.added) toast("이미 목록에 있는 영상이에요.");
    else if (r.already_done) toast(`${r.added}개를 추가했어요. ${r.already_done}개는 한국어 자막이 이미 있어 완료로 표시했어요.`);
    else toast(`${r.added}개를 추가했어요.`);
  } catch (e) {
    toast(e.message);
  }
  refresh();
}
$("add-files").onclick = () => added(api("POST", "pick", { kind: "files" }));
$("add-folder").onclick = () => added(api("POST", "pick", { kind: "folder" }));
$("path-form").onsubmit = (e) => {
  e.preventDefault();
  added(api("POST", "jobs", { paths: [e.target.path.value] }));
  e.target.reset();
};
$("start").onclick = () => act(() => api("POST", "start", {}));
$("clear-done").onclick = () => act(() => api("POST", "jobs/clear-done"));
$("setup-download").onclick = () => act(() => api("POST", state.prep.running ? "stop" : "prepare"));

// A dropped file would replace this page, and a page cannot learn its path.
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) toast("끌어 놓기로는 추가할 수 없어요. '영상 추가'를 눌러 주세요.");
});

/* ------------------------------------------------------------ settings */
const PRESET_HELP = {
  standard: "가장 정확하지만 GPU를 많이 써요.",
  stable: "GPU 부담과 발열을 줄여요. 작업 중 화면이 꺼지거나 PC가 다시 켜지면 이걸 고르세요.",
  cpu_safe: "GPU 오류가 계속될 때 써요. 많이 느려요.",
  balanced: "대부분의 PC에 알맞아요.",
  precise: "더 정확하지만 느려요.",
};
const settingName = (el) => (el.id === "preset" ? info.preset_key : el.id);

async function loadInfo() {
  const data = await api("GET", "info");
  const fill = (id, pairs) => $(id).replaceChildren(...pairs.map(([value, textContent]) => h("option", { value, textContent })));
  fill("preset", Object.entries(data.presets));
  fill("whisper_model", data.whisper_models.map((m) => [m, m]));
  fill("gemini_model", data.gemini_models.map((m) => [m, m]));
  return data;
}
for (const el of document.querySelectorAll("[data-setting]"))
  el.onchange = () => act(() => api("PUT", "settings", { [settingName(el)]: el.type === "checkbox" ? el.checked : el.value }));

for (const form of document.querySelectorAll(".key-form"))
  form.onsubmit = async (e) => {
    e.preventDefault();
    const submit = form.querySelector("button");
    submit.disabled = true;
    try {
      await api("PUT", "key", { key: form.key.value });
      form.reset();
      toast("API 키를 연결했어요.");
    } catch (err) {
      toast(err.message);
    }
    submit.disabled = false;
    refresh();
  };
$("open-settings").onclick = () => $("settings").showModal();
$("close-settings").onclick = () => $("settings").close();

/* ------------------------------------------------------------ subtitle editor */
let doc = null; // {id, version, editable, lines:[{id,start,end,text,check,el}], changes:Map}
let current = null;
const video = $("video");

function clock(ms) {
  const s = Math.floor(ms / 1000);
  const mmss = `${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  return s >= 3600 ? `${Math.floor(s / 3600)}:${mmss}` : mmss;
}

async function openEdit(id) {
  let data;
  try {
    data = await api("GET", `jobs/${id}/subtitle`);
    if (!state) await refresh();
  } catch (e) {
    toast(e.message);
    location.hash = "#/";
    return;
  }
  if (location.hash !== `#/edit/${id}`) return; // left while loading
  setDoc(id, data);
  const job = state?.jobs.find((j) => j.id === id);
  $("find").value = "";
  $("only-check").checked = false;
  $("edit-name").textContent = data.file;
  $("edit-save").hidden = !data.editable;
  $("edit-note").hidden = data.editable;
  $("edit-note").textContent = "아직 완성되지 않은 자막이라 보기만 할 수 있어요. 끝까지 만든 뒤에 고칠 수 있어요.";
  const noVideo = !job || job.subtitle_input;
  showPlayer(!noVideo);
  if (!noVideo) video.src = `/api/jobs/${id}/media`;
  $("list-view").hidden = true;
  $("edit-view").hidden = false;
  scrollTo(0, 0);
}

function setDoc(id, data) {
  doc = { ...data, id, changes: new Map() };
  current = null;
  $("lines").replaceChildren(...doc.lines.map(lineRow));
  const odd = doc.lines.filter((l) => l.check).length;
  $("check-label").hidden = !odd;
  $("check-label").lastElementChild.textContent = `한글이 없는 줄만 (${odd})`;
  if (!odd) $("only-check").checked = false;
  filterLines();
  drawSave();
}

function lineRow(line) {
  const text = h("textarea", { value: line.text, rows: line.text.split("\n").length, readOnly: !doc.editable, spellcheck: false, ariaLabel: `${clock(line.start)} 자막` });
  text.oninput = () => {
    if (text.value === line.text) doc.changes.delete(line.id);
    else doc.changes.set(line.id, text.value);
    line.el.classList.toggle("dirty", doc.changes.has(line.id));
    if (line === current) $("caption").textContent = text.value;
    drawSave();
  };
  line.input = text;
  line.el = h("li", { className: line.check ? "odd" : "" }, h("button", { textContent: clock(line.start), title: "이 장면 재생", onclick: () => playFrom(line) }), text);
  return line.el;
}

function drawSave() {
  $("edit-save").disabled = !doc.changes.size;
  $("edit-save").textContent = doc.changes.size ? `${doc.changes.size}줄 저장` : "저장";
}

function filterLines() {
  const word = $("find").value.trim().toLowerCase();
  let shown = 0;
  for (const l of doc.lines) {
    l.el.hidden = (word && !l.input.value.toLowerCase().includes(word)) || ($("only-check").checked && !l.check);
    shown += !l.el.hidden;
  }
  $("no-lines").hidden = shown > 0;
}
$("find").oninput = filterLines;
$("only-check").onchange = filterLines;

let saving = false;
async function saveEdit() {
  if (!doc?.changes.size || saving) return;
  saving = true;
  $("edit-save").disabled = true;
  const y = scrollY;
  try {
    const data = await api("PUT", `jobs/${doc.id}/subtitle`, { version: doc.version, changes: Object.fromEntries(doc.changes) });
    setDoc(doc.id, data);
    scrollTo(0, y);
    toast("저장했어요.");
  } catch (e) {
    toast(e.message);
    drawSave();
  }
  saving = false;
}
$("edit-save").onclick = saveEdit;
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s" && doc) {
    e.preventDefault();
    saveEdit();
  }
});

function showPlayer(on) {
  $("player").hidden = !on;
  document.querySelector(".edit-body").classList.toggle("no-video", !on);
  if (on) {
    document.querySelector(".screen").hidden = false;
    $("player-note").textContent = "시간을 누르면 그 장면부터 재생해요.";
  }
}
video.onerror = () => {
  if (!video.getAttribute("src")) return;
  document.querySelector(".screen").hidden = true;
  $("player-note").textContent = "이 영상 형식은 브라우저에서 재생할 수 없어요. 자막은 그대로 고칠 수 있어요.";
};
function playFrom(line) {
  if ($("player").hidden || document.querySelector(".screen").hidden) return;
  video.currentTime = line.start / 1000 + 0.01;
  video.play().catch(() => {});
}
video.ontimeupdate = () => {
  if (!doc) return;
  const now = video.currentTime * 1000;
  let lo = 0, hi = doc.lines.length; // last line that has started
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (doc.lines[mid].start <= now) lo = mid + 1;
    else hi = mid;
  }
  const line = lo && now < doc.lines[lo - 1].end ? doc.lines[lo - 1] : null;
  if (line === current) return;
  current?.el.classList.remove("on");
  current = line;
  $("caption").textContent = line ? line.input.value : "";
  if (!line) return;
  line.el.classList.add("on");
  if (!video.paused && document.activeElement?.tagName !== "TEXTAREA") line.el.scrollIntoView({ block: "center" });
};

function closeEdit() {
  doc = current = null;
  video.pause();
  video.removeAttribute("src");
  video.load();
  $("caption").textContent = "";
  $("lines").replaceChildren();
  $("edit-view").hidden = true;
  $("list-view").hidden = false;
}

let leaving = false;
async function route() {
  const id = location.hash.match(/^#\/edit\/(\w+)$/)?.[1];
  if (doc && doc.id !== id && doc.changes.size && !leaving) {
    history.replaceState(null, "", `#/edit/${doc.id}`); // stay until answered
    if (!(await ask(`저장하지 않은 수정이 ${doc.changes.size}줄 있어요. 버리고 나갈까요?`, "버리고 나가기"))) return;
    leaving = true;
    location.hash = id ? `#/edit/${id}` : "#/";
    return;
  }
  leaving = false;
  if (doc?.id === id) return;
  if (doc) closeEdit();
  if (id) await openEdit(id);
}
addEventListener("hashchange", route);
addEventListener("beforeunload", (e) => doc?.changes.size && e.preventDefault());

refresh().then(route);
