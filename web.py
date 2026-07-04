#!/usr/bin/env python3
"""Веб-интерфейс RAG-агента (День 22).

Возможности:
  * выбор индекса/модели эмбеддингов из общей папки;
  * «Запрос» — ответ Без RAG и С RAG рядом + источники; кнопки «RAG-данные»
    (что нашли и что отправили в LLM) и «LLM-запросы» (полный HTTP request+
    response каждого вызова, включая system-промпт);
  * «Область поиска» (scope) — ограничить поиск главой (фильтр по метаданным)
    или искать по всей книге;
  * «Авто-анализ» — редактируемые контрольные вопросы (Вопрос / Ожидаемый
    ответ / Область), прогон и оценка КОРРЕКТНОСТЬ+ПОЛНОТА (0–100) с понятным
    вердиктом (RAG лучше / Без RAG лучше / одинаково);
  * «Ручной» — свой вопрос + ожидаемый ответ.

Запуск:  uvicorn web:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from index_io import list_indexes
from rag import ask
from eval import evaluate_one
from questions import all_questions
from config import has_deepseek
from llm_client import trace_reset, trace_get

app = FastAPI(title="День 22 — RAG-агент")


@app.get("/indexes")
def indexes():
    return {"indexes": list_indexes(), "has_deepseek": has_deepseek()}


@app.get("/questions")
def questions():
    return {"questions": all_questions()}


@app.post("/ask")
def do_ask(payload: dict):
    idx = payload["index"]
    q = payload["question"].strip()
    k = int(payload.get("k", 5))
    if not q:
        return JSONResponse({"error": "пустой вопрос"}, status_code=400)
    scope = payload.get("scope", "").strip()
    trace_reset()
    res = ask(idx, q, "both", k, scope)
    res["trace"] = trace_get()
    return res


@app.post("/evaluate_one")
def do_eval_one(payload: dict):
    idx = payload["index"]
    k = int(payload.get("k", 5))
    q = {
        "id": payload.get("id"),
        "question": payload["question"].strip(),
        "expected_answer": payload.get("expected_answer", "").strip(),
        "scope": payload.get("scope", "").strip(),
    }
    if not q["question"]:
        return JSONResponse({"error": "пустой вопрос"}, status_code=400)
    trace_reset()
    res = evaluate_one(q, idx, k)
    res["trace"] = trace_get()
    return res


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


HTML = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>День 22 — RAG-агент</title>
<style>
  :root { --bg:#0f1420; --card:#1a2233; --line:#2b3651; --fg:#e6ecf5; --mut:#8ba0c0;
          --acc:#4f8cff; --good:#3ecf8e; --warn:#f4b740; --bad:#ff6b6b; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; }
  header { padding:14px 20px; background:var(--card); border-bottom:1px solid var(--line);
           display:flex; gap:16px; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:16px; margin:0; }
  select, input, textarea, button { font:inherit; color:var(--fg);
           background:#0e1626; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
  button { background:var(--acc); border-color:var(--acc); color:#fff; cursor:pointer; }
  button.sec { background:#233047; border-color:var(--line); }
  button:disabled { opacity:.5; cursor:wait; }
  label.fld { display:block; font-size:12px; color:var(--mut); margin:8px 0 3px; }
  .wrap { max-width:1180px; margin:0 auto; padding:18px 20px; }
  .tabs { display:flex; gap:8px; margin-bottom:16px; }
  .tabs button { background:#1a2233; border:1px solid var(--line); }
  .tabs button.on { background:var(--acc); border-color:var(--acc); }
  .tab { display:none; } .tab.on { display:block; }
  textarea { width:100%; min-height:60px; resize:vertical; }
  .cols { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:14px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; }
  .card h3 { margin:0 0 8px; font-size:13px; color:var(--mut); }
  .ans { white-space:pre-wrap; }
  .src { border-top:1px dashed var(--line); margin-top:8px; padding-top:8px; font-size:13px; }
  .src b { color:var(--acc); } .src .txt { color:var(--mut); font-size:12px; }
  table { width:100%; border-collapse:collapse; margin-top:12px; font-size:13px; }
  th,td { border-bottom:1px solid var(--line); padding:7px 8px; text-align:left; vertical-align:top; }
  th { color:var(--mut); font-weight:600; }
  .g-correct { color:var(--good); } .g-partial { color:var(--warn); } .g-wrong { color:var(--bad); }
  .mut { color:var(--mut); } .row { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .sum { margin-top:12px; padding:12px 14px; background:#12203a; border:1px solid var(--line); border-radius:10px; }
  .btnrow { margin-top:10px; display:flex; gap:8px; flex-wrap:wrap; }
  .details { margin-top:10px; background:#0c1322; border:1px solid var(--line); border-radius:10px; padding:12px; }
  .details pre { white-space:pre-wrap; word-break:break-word; background:#070c17; border:1px solid var(--line);
                 border-radius:8px; padding:9px; font-size:12px; overflow-x:auto; margin:6px 0; }
  .details .sub { color:var(--acc); font-weight:600; margin-top:10px; font-size:12px; }
  .details details { border:1px solid var(--line); border-radius:8px; padding:6px 10px; margin:6px 0; background:#0e1626; }
  .details summary { cursor:pointer; }
  .msg { white-space:pre-wrap; border-left:2px solid var(--line); padding-left:8px; margin:4px 0; font-size:12px; }
  .srcitem { border-left:2px solid var(--acc); padding-left:8px; margin:6px 0; }
  .qrow { border:1px solid var(--line); border-radius:10px; padding:8px 10px; margin:8px 0; position:relative; }
  .qrow .qnum { position:absolute; right:10px; top:8px; color:var(--mut); }
  .qrow .del { position:absolute; right:36px; top:6px; padding:2px 8px; }
  .scopebadge { font-size:12px; }
</style></head>
<body>
<header>
  <h1>🔎 День 22 — RAG-агент</h1>
  <div class="row">
    <label class="mut">Индекс / эмбеддер:</label>
    <select id="idx"></select>
    <label class="mut">k:</label>
    <input id="k" type="number" value="5" min="1" max="15" style="width:64px">
    <span id="djs" class="mut"></span>
  </div>
</header>
<div class="wrap">
  <div class="tabs">
    <button class="on" data-t="ask">Запрос (No-RAG / RAG)</button>
    <button data-t="auto">Авто-анализ</button>
    <button data-t="manual">Ручной вопрос</button>
  </div>

  <!-- ЗАПРОС -->
  <div class="tab on" id="tab-ask">
    <label class="fld">Вопрос</label>
    <textarea id="q">What is the difference between authentication and authorization?</textarea>
    <label class="fld">Область поиска — глава (напр. Chapter 16) или пусто = вся книга</label>
    <input id="scope" style="width:100%" placeholder="пусто = искать по всей книге">
    <div class="btnrow"><button onclick="doAsk()">Сравнить</button>
      <span id="askStatus" class="mut"></span></div>
    <div class="cols">
      <div class="card"><h3>Без RAG (память модели)</h3><div id="norag" class="ans mut">—</div></div>
      <div class="card"><h3>С RAG (по источникам)</h3><div id="rag" class="ans mut">—</div>
        <div id="src" class="src"></div></div>
    </div>
    <div class="btnrow">
      <button class="sec" onclick="toggle('askRag','ask')">🔍 RAG-данные</button>
      <button class="sec" onclick="toggle('askTrace','ask')">🛈 LLM-запросы</button>
    </div>
    <div id="askDetails" class="details" style="display:none"></div>
  </div>

  <!-- АВТО -->
  <div class="tab" id="tab-auto">
    <div class="row"><b>Контрольные вопросы</b>
      <span class="mut">— каждое поле подписано; можно менять / добавлять / удалять перед запуском</span></div>
    <div id="qeditor"></div>
    <div class="btnrow">
      <button class="sec" onclick="addQ()">＋ Добавить вопрос</button>
      <button class="sec" onclick="resetQ()">↺ Сбросить к стандартным</button>
      <button onclick="runAuto()" id="autoBtn">▶ Прогнать</button>
      <span id="autoStatus" class="mut"></span>
    </div>
    <table id="autoTbl"><thead><tr><th>#</th><th>Вопрос</th>
      <th>Без RAG<br><span class="mut" style="font-weight:400">корр·полн</span></th>
      <th>С RAG<br><span class="mut" style="font-weight:400">корр·полн</span></th>
      <th>Вердикт</th><th>Область</th><th></th></tr></thead><tbody></tbody></table>
    <div id="autoSum" class="sum" style="display:none"></div>
    <div id="autoDetails" class="details" style="display:none"></div>
  </div>

  <!-- РУЧНОЙ -->
  <div class="tab" id="tab-manual">
    <label class="fld">Вопрос</label>
    <textarea id="mq" placeholder="Your question…"></textarea>
    <label class="fld">Ожидаемый ответ — что должно быть в правильном ответе</label>
    <textarea id="mexp" placeholder="Expected answer…"></textarea>
    <label class="fld">Область поиска — глава или пусто = вся книга</label>
    <input id="mscope" style="width:100%" placeholder="напр. Chapter 16 (или пусто)">
    <div class="btnrow"><button onclick="doManual()">Оценить</button>
      <span id="mStatus" class="mut"></span></div>
    <div id="mOut"></div>
    <div class="btnrow" id="mBtns" style="display:none">
      <button class="sec" onclick="toggle('mRag','m')">🔍 RAG-данные</button>
      <button class="sec" onclick="toggle('mTrace','m')">🛈 LLM-запросы</button>
    </div>
    <div id="mDetails" class="details" style="display:none"></div>
  </div>
</div>

<script>
const $ = s => document.querySelector(s);
const esc = s => (s==null?'':String(s)).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
const escA = s => esc(s).replace(/"/g,'&quot;');
let INDEXES=[], AUTO_Q=[], AUTO_RES=[], LAST={ask:null, m:null};

async function loadIndexes(){
  const r = await (await fetch('/indexes')).json();
  INDEXES = r.indexes;
  $('#idx').innerHTML = INDEXES.map(i =>
    `<option value="${i.name}">${i.embedder} · ${i.strategy} · ${i.corpus} · ${i.num_chunks}ч</option>`).join('');
  $('#djs').textContent = r.has_deepseek ? '🟢 DeepSeek-судья вкл.' : '⚪ судья выкл. (нет ключа)';
}
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('on'));
  document.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));
  b.classList.add('on'); $('#tab-'+b.dataset.t).classList.add('on');
  if(b.dataset.t==='auto' && !AUTO_Q.length) loadQ();
});
const idx = () => $('#idx').value, kv = () => $('#k').value;

// ---------- оценки / вердикт / область ----------
const clsPct = p => p>=80?'g-correct':p>=50?'g-partial':'g-wrong';
function scoreCell(c, f){
  if(c==null && f==null) return '<span class="mut">—</span>';
  return `<span class="${clsPct(c)}">корр ${c}%</span> · <span class="${clsPct(f)}">полн ${f}%</span>`;
}
const verdictRu = v => v==='rag' ? '✅ RAG лучше'
                     : v==='norag' ? '⚠️ Без RAG лучше'
                     : '➖ одинаково';
function scopeBadge(scope, applied){
  if(!scope) return '<span class="mut scopebadge">вся книга</span>';
  return applied ? `<span class="g-correct scopebadge">🔒 ${esc(scope)}</span>`
                 : `<span class="g-partial scopebadge">⚠ «${esc(scope)}» не применён (нет разделов) → вся книга</span>`;
}

// ---------- источники / трасса / RAG-данные ----------
function renderSources(src){
  if(!src || !src.length) return '';
  return '<b>Источники:</b><br>' + src.map(s =>
    `<div style="margin:4px 0"><b>[${s.label}]</b> ${esc(s.citation)}
     <span class="mut">· ${s.chunk_id} · score ${s.score}</span>
     <div class="txt">${esc((s.text||'').replace(/\s+/g,' ').slice(0,180))}…</div></div>`).join('');
}
function renderRagData(rag){
  if(!rag || !rag.sources) return '<div class="mut">RAG не использовался.</div>';
  const src = rag.sources.map(s=>`<div class="srcitem"><b>[${s.label}]</b> ${esc(s.citation)}
     <span class="mut">· score ${s.score} · ${s.chunk_id}</span>
     <div class="msg">${esc(s.text||'')}</div></div>`).join('');
  return `<div class="sub">Область: ${scopeBadge(rag.scope, rag.scope_applied)} · кандидатов в поиске: ${rag.n_candidates??'—'}</div>
    <div class="sub">🔍 Найдено в RAG (${rag.sources.length} чанков):</div>${src}
    <div class="sub">📤 System-промпт → LLM:</div><pre>${esc(rag.system||'')}</pre>
    <div class="sub">📤 User-сообщение (контекст + вопрос) → LLM:</div><pre>${esc(rag.prompt||'')}</pre>`;
}
function renderTrace(trace){
  if(!trace || !trace.length) return '<div class="mut">нет вызовов</div>';
  return trace.map((t,i)=>{
    const req=t.request, res=t.response;
    const msgs=(req.body.messages||[]).map(m=>
      `<div class="msg"><b>${m.role}</b>:\n${esc(m.content)}</div>`).join('');
    return `<details ${i===0?'open':''}>
      <summary>#${i+1} <b>[${t.label}]</b> ${req.method} ${esc(req.url)} → ${res.status}</summary>
      <div class="sub">Сообщения (включая system):</div>${msgs}
      <div class="sub">Полный REQUEST body:</div><pre>${esc(JSON.stringify(req.body,null,2))}</pre>
      <div class="sub">Заголовки (ключ замаскирован):</div><pre>${esc(JSON.stringify(req.headers,null,2))}</pre>
      <div class="sub">Полный RESPONSE:</div><pre>${esc(JSON.stringify(res.body,null,2))}</pre>
    </details>`;
  }).join('');
}
function toggle(what, scope){
  const box = $('#'+(scope==='ask'?'askDetails':'mDetails'));
  const data = LAST[scope]; if(!data) return;
  const kind = what.endsWith('Trace') ? 'trace' : 'rag';
  if(box.dataset.shown===what && box.style.display!=='none'){ box.style.display='none'; box.dataset.shown=''; return; }
  box.innerHTML = kind==='trace' ? renderTrace(data.trace)
                                 : renderRagData(scope==='ask' ? data.rag : data.ragData);
  box.style.display='block'; box.dataset.shown=what;
}

// ---------- ЗАПРОС ----------
async function doAsk(){
  $('#askStatus').textContent='⏳ запрос к модели…'; $('#norag').textContent='…'; $('#rag').textContent='…'; $('#src').innerHTML='';
  $('#askDetails').style.display='none'; $('#askDetails').dataset.shown='';
  const r = await (await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:idx(),question:$('#q').value,scope:$('#scope').value,k:kv()})})).json();
  LAST.ask = r;
  $('#norag').textContent = r.norag || '—'; $('#norag').className='ans';
  $('#rag').textContent = r.rag?.answer || '—'; $('#rag').className='ans';
  $('#src').innerHTML = renderSources(r.rag?.sources) +
    `<div style="margin-top:6px">Область: ${scopeBadge(r.rag?.scope, r.rag?.scope_applied)}</div>`;
  $('#askStatus').textContent = '✓ готово · вызовов LLM: '+(r.trace?.length||0);
}

// ---------- АВТО: редактор вопросов ----------
async function loadQ(){
  AUTO_Q = (await (await fetch('/questions')).json()).questions.map(q=>({...q}));
  renderQEditor();
}
function renderQEditor(){
  $('#qeditor').innerHTML = AUTO_Q.map((q,i)=>`<div class="qrow">
    <span class="qnum">#${i+1}</span>
    <button class="sec del" onclick="delQ(${i})" title="удалить">✕</button>
    <label class="fld">Вопрос</label>
    <input value="${escA(q.question)}" oninput="AUTO_Q[${i}].question=this.value" style="width:100%">
    <label class="fld">Ожидаемый ответ</label>
    <input value="${escA(q.expected_answer||'')}" oninput="AUTO_Q[${i}].expected_answer=this.value" style="width:100%">
    <label class="fld">Область поиска (глава или пусто = вся книга)</label>
    <input value="${escA(q.scope||'')}" oninput="AUTO_Q[${i}].scope=this.value" style="width:100%" placeholder="напр. Chapter 16">
  </div>`).join('');
}
function addQ(){ AUTO_Q.push({question:'',expected_answer:'',scope:''}); renderQEditor(); }
function delQ(i){ AUTO_Q.splice(i,1); renderQEditor(); }
function resetQ(){ loadQ(); }

async function runAuto(){
  const qs = AUTO_Q.filter(q=>q.question && q.question.trim());
  if(!qs.length){ $('#autoStatus').textContent='нет вопросов'; return; }
  const tb = $('#autoTbl').querySelector('tbody'); tb.innerHTML=''; AUTO_RES=[];
  $('#autoBtn').disabled=true; $('#autoSum').style.display='none'; $('#autoDetails').style.display='none';
  const acc={nc:0,nf:0,rc:0,rf:0,n:0,v:{rag:0,norag:0,equal:0}};
  for(let i=0;i<qs.length;i++){
    $('#autoStatus').textContent=`⏳ ${i+1}/${qs.length}…`;
    const q=qs[i];
    const r = await (await fetch('/evaluate_one',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({...q,index:idx(),k:kv()})})).json();
    AUTO_RES.push(r);
    const g=r.grade||{};
    if(g.verdict){ acc.n++; acc.nc+=g.norag_correct||0; acc.nf+=g.norag_complete||0;
                   acc.rc+=g.rag_correct||0; acc.rf+=g.rag_complete||0;
                   if(g.verdict in acc.v) acc.v[g.verdict]++; }
    const tr=document.createElement('tr');
    tr.innerHTML=`<td>${i+1}</td><td>${esc(q.question)}
        <div class="mut" style="font-size:12px">✔ ${esc(q.expected_answer||'')}</div></td>
      <td>${scoreCell(g.norag_correct,g.norag_complete)}</td>
      <td>${scoreCell(g.rag_correct,g.rag_complete)}</td>
      <td>${verdictRu(g.verdict)}<div class="mut" style="font-size:11px">${esc(g.comment||'')}</div></td>
      <td>${scopeBadge(r.scope, r.scope_applied)}</td>
      <td><button class="sec" onclick="showAuto(${i},'rag')">🔍</button>
          <button class="sec" onclick="showAuto(${i},'trace')">🛈</button></td>`;
    tb.appendChild(tr);
  }
  $('#autoStatus').textContent='✓ готово'; $('#autoBtn').disabled=false;
  const n=Math.max(acc.n,1);
  $('#autoSum').style.display='block';
  $('#autoSum').innerHTML=`<b>Среднее по ${acc.n} оценённым вопросам:</b><br>
    <span class="mut">Без RAG:</span> корректность <b class="${clsPct(Math.round(acc.nc/n))}">${Math.round(acc.nc/n)}%</b>,
      полнота <b class="${clsPct(Math.round(acc.nf/n))}">${Math.round(acc.nf/n)}%</b><br>
    <span class="mut">С RAG:</span> корректность <b class="${clsPct(Math.round(acc.rc/n))}">${Math.round(acc.rc/n)}%</b>,
      полнота <b class="${clsPct(Math.round(acc.rf/n))}">${Math.round(acc.rf/n)}%</b><br>
    Вердикты: ✅ RAG лучше — ${acc.v.rag} · ⚠️ Без RAG лучше — ${acc.v.norag} · ➖ одинаково — ${acc.v.equal}`;
}
function showAuto(i, kind){
  const r = AUTO_RES[i]; const box=$('#autoDetails');
  box.innerHTML = kind==='trace' ? renderTrace(r.trace)
    : renderRagData({sources:r.sources, system:r.rag_system, prompt:r.rag_prompt,
                     scope:r.scope, scope_applied:r.scope_applied});
  box.style.display='block';
}

// ---------- РУЧНОЙ ----------
async function doManual(){
  $('#mStatus').textContent='⏳ …'; $('#mOut').innerHTML=''; $('#mBtns').style.display='none';
  $('#mDetails').style.display='none'; $('#mDetails').dataset.shown='';
  const r = await (await fetch('/evaluate_one',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index:idx(),k:kv(),question:$('#mq').value,
      expected_answer:$('#mexp').value,scope:$('#mscope').value})})).json();
  LAST.m = {trace:r.trace, ragData:{sources:r.sources, system:r.rag_system, prompt:r.rag_prompt,
                                    scope:r.scope, scope_applied:r.scope_applied}};
  const g=r.grade||{};
  $('#mOut').innerHTML=`<div class="cols">
    <div class="card"><h3>Без RAG · ${scoreCell(g.norag_correct,g.norag_complete)}</h3><div class="ans">${esc(r.norag_answer||'—')}</div></div>
    <div class="card"><h3>С RAG · ${scoreCell(g.rag_correct,g.rag_complete)}</h3><div class="ans">${esc(r.rag_answer||'—')}</div>
      <div class="src">${renderSources(r.sources)}</div></div></div>
    <div class="sum">Вердикт: <b>${verdictRu(g.verdict)}</b>. ${esc(g.comment||'')}<br>
      Область: ${scopeBadge(r.scope, r.scope_applied)}</div>`;
  $('#mStatus').textContent='✓ готово · вызовов LLM: '+(r.trace?.length||0);
  $('#mBtns').style.display='flex';
}
loadIndexes();
</script>
</body></html>"""
