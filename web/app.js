const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const label = (n) => n.replace(/_/g, " ");
const pct = (v) => `${Math.round(v * 100)}%`;
const prob = (v) => `${Math.min(99, Math.round(v * 100))}%`; // a model score is never 100% sure

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${r.status})`);
  return body;
}

// ---------- tabs ----------
for (const t of document.querySelectorAll(".tab")) {
  t.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
    document.querySelectorAll(".view").forEach((v) => (v.hidden = v.id !== `view-${t.dataset.view}`));
    if (t.dataset.view === "audit") loadAudit();
    history.replaceState(null, "", `#${t.dataset.view}`);
  };
}

// ---------- model ----------
async function loadModel() {
  try {
    const m = await api("/api/model");
    $("modelRows").innerHTML = m.trained.map((a) => `<tr><td>${esc(label(a.name))}</td><td class="num">${a.ap?.toFixed(2) ?? "-"}</td><td class="num">${a.auto_share != null ? pct(a.auto_share) : "-"}</td></tr>`).join("");
    $("modelNote").textContent = `AP and the share decided automatically are measured on products the model did not train on. Auto-filled tags are at least ${pct(m.target_precision)} precise.`;
  } catch (e) { $("modelNote").textContent = e.message; }
}

// ---------- tagging ----------
const drop = $("drop");
$("files").onchange = (e) => tagFiles([...e.target.files]);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); tagFiles([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))); };

async function tagFiles(files) {
  if (!files.length) return;
  files = files.slice(0, 50);
  const urls = files.map((f) => URL.createObjectURL(f));
  $("results").innerHTML = files.map((f, i) => `<div class="card"><div class="ph"><img src="${urls[i]}" alt=""></div><div class="body"><div class="name">${esc(f.name)}</div><div class="loading">Tagging…</div></div></div>`).join("");
  const fd = new FormData();
  files.forEach((f) => fd.append("files", f));
  if ($("describe").value.trim()) fd.append("describe", $("describe").value.trim());
  try {
    const r = await api("/api/tag", { method: "POST", body: fd });
    render(r, urls);
  } catch (e) {
    $("results").innerHTML = `<div class="empty">${esc(e.message)}</div>`;
  }
}

function render(r, urls) {
  let auto = 0, review = 0;
  $("results").innerHTML = r.results.map((res, i) => {
    const chips = [];
    for (const [name, t] of Object.entries(res.tags)) {
      if (t.described) { if (t.guess) chips.push(`<span class="chip described" title="From your description; not calibrated">${esc(label(name))}<small>${prob(t.p)}</small></span>`); continue; }
      if (t.status === "yes") { auto++; chips.push(`<span class="chip">${esc(label(name))}</span>`); }
      else if (t.status === "review") { review++; if (t.guess) chips.push(`<span class="chip review" title="Needs a person">${esc(label(name))}?<small>${prob(t.p)}</small></span>`); }
      else auto++;
    }
    return `<div class="card" style="animation-delay:${i * 40}ms"><div class="ph"><img src="${urls[i]}" alt=""></div><div class="body"><div class="name">${esc(res.file)}</div><div class="chips">${chips.join("") || '<span class="note">No attribute present</span>'}</div></div></div>`;
  }).join("");
  const s = $("summary");
  s.hidden = false;
  s.innerHTML = `<span><b>${r.results.length}</b>products</span><span><b>${auto}</b>tags decided</span><span><b>${review}</b>for review</span><span><b>${r.seconds}s</b>total</span>`;
}

// ---------- audit ----------
let auditLoaded = false;
async function loadAudit() {
  if (auditLoaded) return;
  let a;
  try { a = await api("/api/audit"); } catch (e) { $("auditLede").textContent = e.message; return; }
  auditLoaded = true;
  const s = a.summary;
  const known = Object.values(s.attributes).reduce((n, v) => n + v.known, 0);
  const unknown = Object.values(s.attributes).reduce((n, v) => n + v.unknown, 0);
  $("auditLede").textContent = a.not_learnable.length === Object.keys(s.attributes).length
    ? "On this catalog the model cannot predict any attribute better than chance, and identical photos carry opposite labels. Fix the labels before training anything on them."
    : `The model learns ${a.learnable.map(label).join(", ")} well enough to check those labels; ${a.not_learnable.map(label).join(", ") || "nothing"} it cannot.`;
  $("auditStats").innerHTML = [
    [s.images, "labelled images"], [`${Math.round((unknown / (known + unknown)) * 100)}%`, "labels unknown"],
    [`${a.conflicting_groups} / ${a.duplicate_groups}`, "duplicate groups that disagree"], [s.missing_files, "labelled files missing"],
  ].map(([v, l]) => `<div><b>${v}</b><span>${l}</span></div>`).join("");

  const decided = a.decided || {};
  $("dups").innerHTML = a.duplicates.filter((d) => d.conflicts.length).map((d) => `<div class="dup">${d.images.map((img) => `
    <figure><img src="/images/${encodeURIComponent(img)}" alt="" loading="lazy"><figcaption><strong>${esc(img)}</strong>
      <table>${Object.entries(d.labels[img]).map(([attr, v]) => `<tr><td>${esc(label(attr))}</td><td class="num ${d.conflicts.includes(attr) ? "bad" : ""}">${v ?? "unknown"}</td></tr>`).join("")}</table>
      <div class="pick">${d.conflicts.map((attr) => `<button class="small ${decided[`${img}|${attr}`] !== undefined ? "done" : ""}" data-img="${esc(img)}" data-attr="${esc(attr)}" data-group="${esc(d.images.join(","))}">${esc(label(attr))}: keep this</button>`).join("")}</div>
    </figcaption></figure>`).join("")}</div>`).join("") || '<p class="note">None found.</p>';

  for (const b of document.querySelectorAll(".dup button")) {
    b.onclick = async () => {
      // keeping one image's value means writing it to every image in the group
      const group = b.dataset.group.split(",");
      const value = a.duplicates.find((d) => d.images.includes(b.dataset.img)).labels[b.dataset.img][b.dataset.attr];
      for (const img of group) {
        await api("/api/corrections", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ image: img, attribute: b.dataset.attr, value, note: `duplicate of ${b.dataset.img}` }) });
      }
      b.classList.add("done");
      b.textContent = `${label(b.dataset.attr)}: kept`;
    };
  }

  $("suspectNote").textContent = a.learnable.length
    ? `${a.suspects.length} labels where a model that never saw the image strongly disagrees. Highest first.`
    : "Skipped: a model that cannot beat chance on an attribute is no judge of its labels.";
  $("suspects").innerHTML = a.suspects.slice(0, 60).map((x) => `<div class="dup"><figure><img src="/images/${encodeURIComponent(x.image)}" alt="" loading="lazy"><figcaption><strong>${esc(x.image)}</strong><br>${esc(label(x.attribute))}: labelled ${x.given}, model ${prob(x.p)}</figcaption></figure></div>`).join("");
}

loadModel();
if (location.hash === "#audit") document.querySelector('[data-view="audit"]').click();
