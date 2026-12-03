// 안태현 PR #8 대시보드(MIT)를 바탕으로 이 엔진에 맞게 다시 작성 (라이선스: web/LICENSE-dashboard)
// 결과 폴더 한 개(조회형 상세 또는 실행형 상태)를 화면에 그린다. 모든 값은 textContent로 넣는다.
// 공격 조건(정상 / 내부자 협력 공격 / 모델 역추적)에 따라 악성 표시·KPI·클라이언트 카드·DLG 표가 바뀐다.
"use strict";

const CIFAR_CLASSES = ["비행기", "자동차", "새", "고양이", "사슴", "개", "개구리", "말", "배", "트럭"];
const CONDITION_NAMES = { normal: "정상", attack: "내부자 협력 공격", dlg: "모델 역추적 공격" };
const NUM_CLIENTS = 10;
const AUDIT_ROW_LIMIT = 300;
const SUMMARY_LABELS = {
  experiment: "실험 ID", env: "환경", attack: "공격", aggregator: "집계", seed: "시드",
  rounds_completed: "완료 라운드", final_val_acc: "최종 검증 정확도", final_test_acc: "최종 테스트 정확도",
  final_test_loss: "최종 테스트 손실", diverged_round: "발산 라운드", rounds_not_updated: "갱신 안 된 라운드",
  total_virtual_time: "가상 시간 합", total_sec: "실제 시간 합(초)", mean_comm_sec: "평균 통신 시간(초)", runner: "실행기",
};

function lastRow(rows) {
  return rows.length ? rows[rows.length - 1] : null;
}

function sumOf(rows, key) {
  return rows.reduce((acc, r) => acc + (isNum(r[key]) ? r[key] : 0), 0);
}

// 실행의 공격 조건. 악성 표시는 "attack"일 때만 한다 (정상·DLG 실행에도 시드로 정한 악성 ID가 기록되지만 조작은 없음)
function attackCondition(detail) {
  // 실행형 진행 중: 요청한 조건 (config.yaml이 써지기 전에도 알 수 있음)
  if (detail.params && CONDITION_NAMES[detail.params.attack]) return detail.params.attack;
  const plan = detail.plan || {};
  if (plan.dlg === true || (detail.dlg || []).length) return "dlg";
  if (typeof plan.attack === "boolean") return plan.attack ? "attack" : "normal";
  const s = detail.summary || {};
  if (s.dlg === true) return "dlg";
  return s.attack === true ? "attack" : "normal";
}

function dlgImageUrl(runId, name) {
  return `/api/run-dlg/${encodePath(runId)}/${encodeURIComponent(name)}`;
}

function dlgSigmas(rows) {
  return [...new Set(rows.map((r) => r.sigma))].filter(isNum).sort((a, b) => a - b);
}

function shortMse(value) {
  return isNum(value) ? value.toPrecision(2) : "-";
}

function finalAccuracy(summary, rounds) {
  if (summary && isNum(summary.final_test_acc)) return { value: summary.final_test_acc, label: "테스트" };
  if (summary && isNum(summary.final_val_acc)) return { value: summary.final_val_acc, label: "검증" };
  const last = lastRow(rounds);
  return last && isNum(last.val_acc) ? { value: last.val_acc, label: "현재 검증" } : null;
}

function renderKpis(detail, condition) {
  const { summary, rounds } = detail;
  const acc = finalAccuracy(summary, rounds);
  setText("kpi-acc", acc ? pct(acc.value) : "-");
  const last = lastRow(rounds);
  setText("kpi-acc-sub", acc ? `${acc.label} 정확도 · 마지막 검증 ${last ? pct(last.val_acc) : "-"}` : "결과 없음");

  setText("kpi-participation", last ? `${last.num_selected ?? "-"} / ${last.num_accepted ?? "-"} / ${last.num_late ?? "-"}` : "-");
  setText("kpi-participation-sub", rounds.length
    ? `전체 ${rounds.length}라운드 합계: ${sumOf(rounds, "num_selected")} / ${sumOf(rounds, "num_accepted")} / ${sumOf(rounds, "num_late")}`
    : "전체 라운드 합계: -");

  renderThirdKpi(detail, condition);

  const s = summary || {};
  const headline = isNum(s.diverged_round)
    ? `R${s.diverged_round}에서 발산`
    : `${s.rounds_completed ?? rounds.length}라운드 · ${s.aggregator ?? (last ? last.aggregator : "-")}`;
  setText("kpi-summary", summary ? headline : `${rounds.length}라운드 진행 중`);
  const plan = detail.plan || {};
  setText("kpi-summary-sub", `환경 ${s.env ?? plan.env_name ?? "-"} · ${CONDITION_NAMES[condition]} · 시드 ${s.seed ?? "-"}`);
}

// 세 번째 카드: 내부자 공격은 채택된 악성 비율, DLG는 복원 결과, 정상은 "공격 없음"
function renderThirdKpi(detail, condition) {
  const rounds = detail.rounds;
  const last = lastRow(rounds);
  if (condition === "attack") {
    setText("kpi-third-label", "채택된 악성 비율 (마지막 라운드)");
    setText("kpi-mal-ratio", last && isNum(last.accepted_malicious_ratio) ? pct(last.accepted_malicious_ratio, 1) : "N/A");
    const meanRatio = mean(rounds.map((r) => r.accepted_malicious_ratio));
    setText("kpi-mal-sub", `전체 악성 비율: ${last ? pct(last.overall_malicious_ratio, 1) : "-"} · 라운드 평균 채택 비율: ${pct(meanRatio, 1)}`);
    return;
  }
  if (condition === "normal") {
    setText("kpi-third-label", "공격");
    setText("kpi-mal-ratio", "없음");
    setText("kpi-mal-sub", "정상 조건: 조작된 업데이트 없음");
    return;
  }
  const rows = detail.dlg || [];
  setText("kpi-third-label", "복원 결과 (최근 라운드, σ = 0)");
  const lastRound = rows.length ? Math.max(...rows.map((r) => r.round)) : null;
  const latest = rows.filter((r) => r.round === lastRound);
  const clean = latest.find((r) => r.sigma === 0);
  setText("kpi-mal-ratio", clean ? `MSE ${shortMse(clean.mse)}` : "복원 전");
  const victims = new Set(rows.map((r) => r.victim)).size;
  const correct = rows.filter((r) => r.label_correct === true).length;
  setText("kpi-mal-sub", rows.length
    ? `피해자 ${victims}명 · 레이블 복원 ${correct}/${rows.length} (모든 σ)`
    : "라운드가 끝나면 서버가 채택된 클라이언트 1명을 복원합니다");
}

function clientState(row, running) {
  if (!row) return running ? { cls: "state-training", text: "◉ 학습·제출 중" } : { cls: "", text: "○ 기록 없음" };
  if (!row.selected) return { cls: "state-unselected", text: "— 미선택" };
  if (row.accepted) return { cls: "state-accepted", text: `● 채택 (노름 ${num(row.norm_defended, 2)})` };
  return { cls: "state-delayed", text: `▲ 제외: ${row.reason ?? "-"}` };
}

// DLG 조건: 채택된 클라이언트 = 서버가 업데이트를 받아 복원할 수 있었던 사람(노출됨), 그중 1명이 실제 피해자
function dlgClientState(row, victimRow) {
  if (!row) return null;
  if (victimRow) return { cls: "state-victim", text: `◆ 복원됨 (이미지 #${victimRow.image_index} ${victimRow.class ?? ""})` };
  if (!row.selected) return { cls: "state-unselected", text: "— 미선택 · 공격 불가" };
  if (row.accepted) return { cls: "state-accepted", text: "● 노출됨 (업데이트 채택)" };
  return { cls: "state-delayed", text: `▲ 제외 (${row.reason ?? "-"}) · 공격 불가` };
}

// 실행 중인 라운드(아직 clients.csv에 없음): progress.json으로 클라이언트마다 학습 진행을 보여 준다
function liveTrainingState(progress, cid) {
  if (!(progress.participants || []).includes(cid)) return { cls: "state-unselected", text: "— 이번 라운드 미선택" };
  if (progress.current === cid) return { cls: "state-training", text: "◉ 로컬 학습 중…" };
  if ((progress.trained || []).includes(cid)) {
    return progress.phase === "submitting"
      ? { cls: "state-trained", text: "⇪ 서버에 제출 중" }
      : { cls: "state-trained", text: "✓ 학습 완료 · 제출 대기" };
  }
  return { cls: "state-waiting", text: "○ 학습 대기" };
}

// DLG 복원이 진행 중인 피해자 (복원 기록은 σ 3개가 모두 끝나야 생긴다)
function dlgInProgressState(progress, roundNumber, cid) {
  const dlg = progress && progress.phase === "dlg" ? progress.dlg : null;
  if (!dlg || dlg.finished || dlg.round !== roundNumber || dlg.victim !== cid) return null;
  const sigma = isNum(dlg.sigma) ? `σ = ${dlg.sigma}` : "준비";
  const attempt = isNum(dlg.attempt) && dlg.attempt > 1 ? `, 시작값 ${dlg.attempt}번째 시도` : "";
  return { cls: "state-victim", text: `◆ 복원 중… (${sigma}${attempt}) · ${(dlg.done || []).length}/3` };
}

function renderClientGrid(detail, running, condition) {
  const grid = clear(byId("client-grid"));
  const plan = detail.plan || {};
  const malicious = new Set(condition === "attack" ? plan.malicious || [] : []);
  const delayed = new Set(plan.delayed || []);
  const lastRound = lastRow(detail.rounds);
  const progress = running ? detail.progress : null;
  const inFlight = Boolean(progress && isNum(progress.round) && (!lastRound || progress.round > lastRound.round)
    && (progress.phase === "training" || progress.phase === "submitting"));
  const rows = new Map(detail.clients
    .filter((r) => lastRound && r.round === lastRound.round)
    .map((r) => [r.client, r]));
  // 피해자 표시는 마지막 라운드의 복원이 끝난 뒤에 생긴다 (복원은 라운드 기록 다음에 돈다)
  const dlgRows = inFlight ? [] : (detail.dlg || []).filter((r) => lastRound && r.round === lastRound.round);
  for (let cid = 0; cid < NUM_CLIENTS; cid += 1) {
    const victimRows = dlgRows.filter((r) => r.victim === cid);
    let state;
    if (inFlight) {
      state = liveTrainingState(progress, cid);
    } else if (running && !lastRound && !progress) {
      // 실행 직후: 데이터·모델을 불러오는 동안 (첫 클라이언트가 학습을 시작하면 progress.json이 생긴다)
      state = { cls: "state-waiting", text: "○ 실행 준비 중…" };
    } else {
      const restoring = condition === "dlg" && !victimRows.length && lastRound
        ? dlgInProgressState(progress, lastRound.round, cid) : null;
      const dlgState = condition === "dlg" ? dlgClientState(rows.get(cid), victimRows[0]) : null;
      state = restoring || dlgState || clientState(rows.get(cid), running);
    }
    const badges = el("div");
    if (malicious.has(cid)) badges.appendChild(el("span", { className: "role-badge badge-malicious", text: "악성" }));
    if (delayed.has(cid)) badges.appendChild(el("span", { className: "role-badge badge-delay", text: "지연" }));
    const children = [
      el("div", { className: "client-card-top" }, [el("span", { className: "client-name", text: `Client #${cid}` }), badges]),
      el("div", { className: "client-status-text", text: state.text }),
    ];
    const clean = victimRows.find((r) => r.sigma === 0) || victimRows[0];
    if (clean) {
      children.push(el("div", { className: "client-dlg-thumbs" }, [
        el("img", { className: "client-thumb", attrs: { src: dlgImageUrl(detail.id, clean.original), alt: `원본 ${clean.image_index}` } }),
        el("span", { className: "client-thumb-arrow", text: "→" }),
        el("img", { className: "client-thumb", attrs: { src: dlgImageUrl(detail.id, clean.reconstructed), alt: `복원 σ=${clean.sigma}` } }),
      ]));
    }
    grid.appendChild(el("div", { className: `client-card ${state.cls}` }, children));
  }
}

function renderRoundsTable(rounds, condition) {
  const showMalicious = condition === "attack";
  const rows = rounds.slice().reverse().map((r) => cellsRow([
    `R${r.round}`, pct(r.val_acc), num(r.val_loss, 4), r.num_selected, r.num_accepted, r.num_late,
    showMalicious ? r.malicious_selected : "-", showMalicious ? r.malicious_accepted : "-",
    showMalicious ? pct(r.accepted_malicious_ratio, 1) : "-",
    tag(r.updated ? "갱신" : `안 함 (${r.skip_reason ?? "-"})`, r.updated ? "ok" : "warn"),
    num(r.aggregate_norm, 3), num(r.virtual_elapsed, 1),
  ]));
  fillRows("rounds-tbody", rows, "rounds.csv 기록이 없습니다.", 12);
}

function renderBreakdown(detail) {
  const box = clear(byId("breakdown"));
  const testRows = detail.class_acc.filter((r) => r.split === "test");
  const classRows = testRows.length ? testRows : detail.class_acc.filter((r) => r.split === "val");
  const split = testRows.length ? "테스트" : "검증";
  if (!classRows.length) {
    box.appendChild(el("div", { className: "empty-state", text: "class_acc.csv가 없습니다." }));
    return;
  }
  const classItems = classRows.slice().sort((a, b) => a.class - b.class).map((r) => ({
    label: `${CIFAR_CLASSES[r.class] ?? r.class}(${r.class})`, value: r.acc, text: pct(r.acc, 1),
  }));
  box.appendChild(barRows(`클래스별 ${split} 정확도 (R${classRows[0].round})`, classItems));
  const clientTest = detail.client_acc.filter((r) => r.split === (testRows.length ? "test" : "val"));
  if (clientTest.length) {
    const clientItems = clientTest.slice().sort((a, b) => a.client - b.client).map((r) => ({
      label: `Client #${r.client}`, value: r.weighted_acc, text: pct(r.weighted_acc, 1),
    }));
    box.appendChild(barRows(`클라이언트 분포 가중 ${split} 정확도`, clientItems));
  }
}

function clientAggregates(detail, condition) {
  const plan = detail.plan || {};
  const showMalicious = condition === "attack";
  const malicious = new Set(showMalicious ? plan.malicious || [] : []);
  const delayed = new Set(plan.delayed || []);
  const lastAcc = new Map(detail.client_acc.filter((r) => r.split === "val").map((r) => [r.client, r.weighted_acc]));
  const ids = [...new Set(detail.clients.map((r) => r.client))].filter(isNum).sort((a, b) => a - b);
  return ids.map((cid) => {
    const rows = detail.clients.filter((r) => r.client === cid);
    const selected = rows.filter((r) => r.selected);
    const role = malicious.has(cid) || (showMalicious && rows.some((r) => r.malicious)) ? tag("악성", "bad")
      : delayed.has(cid) ? tag("지연", "warn") : tag("정상", "gray");
    return cellsRow([
      `Client #${cid}`, role, rows[0] ? rows[0].num_samples : "-", selected.length,
      selected.filter((r) => r.accepted).length, selected.filter((r) => !r.accepted).length,
      num(mean(selected.map((r) => r.update_norm)), 3), num(mean(selected.map((r) => r.norm_submitted)), 3),
      num(mean(selected.map((r) => r.norm_defended)), 3), pct(lastAcc.get(cid), 1),
    ]);
  });
}

function renderSummaryTable(summary) {
  const rows = summary ? Object.entries(summary).map(([key, value]) => {
    const shown = typeof value === "number" && key.endsWith("_acc") ? pct(value)
      : typeof value === "object" && value !== null ? JSON.stringify(value) : value;
    return el("tr", {}, [el("th", { text: SUMMARY_LABELS[key] || key }), el("td", { text: shown ?? "-" })]);
  }) : [];
  fillRows("summary-tbody", rows, "summary.json이 아직 없습니다 (진행 중이거나 중지됨).", 2);
}

function renderExclusions(exclusions) {
  const rows = exclusions.map((r) => cellsRow([`R${r.round}`, r.client_id ?? "-", r.reason ?? "-", r.detail ?? "-"]));
  fillRows("exclusions-tbody", rows, "제외 기록이 없습니다.", 4);
}

function renderAuditLog(clients, condition) {
  const showMalicious = condition === "attack";
  const rows = clients.slice().reverse().slice(0, AUDIT_ROW_LIMIT).map((r) => {
    const decision = !r.selected ? tag("미선택", "gray") : r.accepted ? tag("채택", "ok") : tag("제외", "warn");
    return cellsRow([
      `R${r.round}`, `Client #${r.client}`, showMalicious && r.malicious ? tag("악성", "bad") : tag("정상", "gray"),
      r.num_samples ?? "-",
      num(r.update_norm), num(r.norm_submitted), num(r.norm_defended), decision, r.reason ?? "-",
      `${num(r.virtual_finish, 1)} / ${num(r.train_sec, 2)}s`,
    ]);
  });
  fillRows("audit-tbody", rows, "기록된 로그가 없습니다.", 10);
}

function renderReplayBox(replay) {
  const box = clear(byId("replay-box"));
  if (!replay) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  box.appendChild(el("strong", { text: "재실행 결과 " }));
  box.appendChild(document.createTextNode(
    `원래 실행: ${replay.source ?? "-"} · 시작 라운드: ${replay.from_round ?? "-"} · 바꾼 조건: ${JSON.stringify(replay.change ?? {})}`));
}

// DLG 조건: 3번 탭 맨 위에 라운드 × σ 표 (행 = 라운드, 열 = 피해자 · 원본 · σ별 복원)
function dlgFigure(runId, name, alt, captions) {
  return el("figure", { className: "dlg-cell" }, [
    name ? el("img", { className: "dlg-cell-img", attrs: { src: dlgImageUrl(runId, name), alt } })
      : el("span", { className: "helper-text", text: "없음" }),
    el("figcaption", {}, captions.map((text) => el("div", { text }))),
  ]);
}

// 복원 칸 설명: MSE, 레이블, 시작값을 바꿔 다시 시도했으면 횟수, 모든 시도가 정체했으면 경고
function dlgCaptions(r) {
  const captions = [`MSE ${shortMse(r.mse)}`, r.label_correct ? "레이블 복원 ✓" : "레이블 복원 ✗"];
  if (isNum(r.attempts) && r.attempts > 1) captions.push(`시작값 ${r.attempts}번째 시도`);
  if (r.stalled === true) captions.push("⚠ 최적화 정체 (방어 효과 아님)");
  return captions;
}

function renderRunDlg(detail, condition) {
  const section = byId("run-dlg-section");
  const rows = detail.dlg || [];
  section.classList.toggle("hidden", condition !== "dlg");
  if (condition !== "dlg") return;
  const sigmas = dlgSigmas(rows);
  headRow("run-dlg-thead", ["라운드", "피해자", "원본", ...sigmas.map((s) => `σ = ${s}`)]);
  const rounds = [...new Set(rows.map((r) => r.round))].sort((a, b) => a - b);
  const body = rounds.map((round) => {
    const roundRows = rows.filter((r) => r.round === round);
    const first = roundRows[0];
    const cells = [
      el("td", { text: `R${round}` }),
      el("td", { text: `Client #${first.victim}` }),
      el("td", {}, [dlgFigure(detail.id, first.original, `원본 ${first.image_index}`,
        [`#${first.image_index}`, `${first.class ?? first.label}`])]),
      ...sigmas.map((sigma) => {
        const r = roundRows.find((row) => row.sigma === sigma);
        return el("td", {}, [r ? dlgFigure(detail.id, r.reconstructed, `복원 σ=${sigma}`, dlgCaptions(r))
          : el("span", { text: "-" })]);
      }),
    ];
    return el("tr", {}, cells);
  });
  fillRows("run-dlg-tbody", body, "첫 라운드의 복원이 끝나면 여기에 한 줄씩 쌓입니다.", 3 + Math.max(sigmas.length, 3));
}

// detail: {id, summary, plan, replay, rounds, clients, class_acc, client_acc, exclusions, dlg}
function renderRun(detail, options = {}) {
  const condition = attackCondition(detail);
  setText("view-title", `${options.live ? "실행형" : "조회형"} · experiments/${detail.id} · ${CONDITION_NAMES[condition]}`);
  renderReplayBox(detail.replay);
  renderKpis(detail, condition);
  renderClientGrid(detail, Boolean(options.running), condition);
  renderTrendChart(byId("trend-chart"), detail.rounds);
  renderRoundsTable(detail.rounds, condition);
  renderBreakdown(detail);
  fillRows("clients-tbody", clientAggregates(detail, condition), "clients.csv 기록이 없습니다.", 10);
  renderSummaryTable(detail.summary);
  renderExclusions(detail.exclusions || []);
  renderAuditLog(detail.clients, condition);
  renderRunDlg(detail, condition);
  const virtual = sumOf(detail.rounds, "virtual_elapsed");
  setText("virtual-time", detail.rounds.length ? `${virtual.toFixed(1)}s` : "-");
  setText("real-time", detail.rounds.length ? `${sumOf(detail.rounds, "total_sec").toFixed(1)}s` : "-");
}
