/**
 * log_collect.js — ai01 의 로그 수집 단순화 (board stage 만)
 *
 * ai01 의 원본을 따라 metadata + stages 구조 유지.
 * 단, stage 는 'board' 하나만. (ML 학습 모델은 4개 stage 기대 — perf/queue/captcha/seat)
 * → board 의 데이터를 perf 에 매핑해서 호환성 확보.
 */

let logData = null;
let currentStage = 'board';
let stageStartTime = null;
let mouseTrajectory = [];
let clicks = [];
let lastMouseMoveTime = 0;
let lastMouseDownTime = 0;

// KST 형식 타임스탬프
function getKstTimestamp() {
    const now = new Date();
    const kstOffset = 9 * 60;
    const kst = new Date(now.getTime() + kstOffset * 60 * 1000);
    const pad = n => String(n).padStart(2, '0');
    return `${kst.getUTCFullYear()}-${pad(kst.getUTCMonth()+1)}-${pad(kst.getUTCDate())}T${pad(kst.getUTCHours())}:${pad(kst.getUTCMinutes())}:${pad(kst.getUTCSeconds())}.${String(kst.getUTCMilliseconds()).padStart(3,'0')}+09:00`;
}

// 환경 정보
async function collectEnvironmentInfo() {
    let ip = '0.0.0.0';
    try {
        const res = await fetch('https://api.ipify.org?format=json');
        const data = await res.json();
        ip = data.ip;
    } catch (e) {}

    return {
        browser: {
            userAgent: navigator.userAgent,
            platform: navigator.platform,
            language: navigator.language,
            webdriver: navigator.webdriver,
            hardwareConcurrency: navigator.hardwareConcurrency,
            screen: {
                w: screen.width,
                h: screen.height,
                ratio: window.devicePixelRatio
            }
        },
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        ip: ip
    };
}

// 세션 시작
async function startCollection(username) {
    // 백엔드에서 flow_id, session_id 받아옴
    const res = await fetch('/collector/api/sessions/', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username })
    });
    
    if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || '세션 생성 실패');
    }
    
    const sessionInfo = await res.json();
    const env = await collectEnvironmentInfo();
    const now = getKstTimestamp();

    logData = {
        metadata: {
            flow_id: sessionInfo.flow_id,
            session_id: sessionInfo.session_id,
            user_email: sessionInfo.username,
            user_ip: env.ip,
            performance_id: 'macro_test',
            performance_title: '매크로 탐지 — 클릭 보드',
            created_at: now,
            flow_start_time: now,
            browser_info: env.browser,
            total_duration_ms: 0,
            is_completed: false
        },
        stages: {}
    };

    // stage 'board' 시작
    stageStartTime = Date.now();
    mouseTrajectory = [];
    clicks = [];
    
    logData.stages.board = {
        entry_time: now,
        viewport: { w: window.innerWidth, h: window.innerHeight },
        mouse_trajectory: [],
        clicks: []
    };

    // ⚠️ ai01 모델 호환을 위해 perf/queue/captcha/seat 도 빈 stage 로 채움
    // (모델이 4개 stage 를 기대하므로, board 데이터를 perf 에 복사 — 종료 시점에)
    ['queue', 'captcha', 'seat'].forEach(s => {
        logData.stages[s] = {
            entry_time: now,
            exit_time: now,
            duration_ms: 0,
            viewport: { w: window.innerWidth, h: window.innerHeight },
            mouse_trajectory: [],
            clicks: []
        };
    });

    return sessionInfo;
}

// 세션 종료 + 서버 전송
async function endCollection(success = true) {
    if (!logData) return null;

    const now = getKstTimestamp();
    const stageEndMs = Date.now() - stageStartTime;

    // board stage 마무리
    logData.stages.board.exit_time = now;
    logData.stages.board.duration_ms = stageEndMs;
    logData.stages.board.mouse_trajectory = mouseTrajectory;
    logData.stages.board.clicks = clicks;

    // ai01 모델 호환: board 의 데이터를 perf 에 복사 (모델이 perf 기준으로 학습됨)
    logData.stages.perf = {
        entry_time: logData.stages.board.entry_time,
        exit_time: logData.stages.board.exit_time,
        duration_ms: logData.stages.board.duration_ms,
        viewport: logData.stages.board.viewport,
        mouse_trajectory: [...mouseTrajectory],
        clicks: [...clicks]
    };

    // 메타데이터 마무리
    const flowStartTime = new Date(logData.metadata.flow_start_time);
    logData.metadata.flow_end_time = now;
    logData.metadata.total_duration_ms = Date.now() - flowStartTime.getTime();
    logData.metadata.is_completed = success;
    logData.metadata.completion_status = success ? 'success' : 'failed';

    try {
        const res = await fetch('/collector/api/logs/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(logData)
        });
        const result = await res.json();
        console.log('[Collect] 전송 완료:', result);
        return result;
    } catch (err) {
        console.error('[Collect] 전송 실패:', err);
        return null;
    }
}

// 마우스/클릭 이벤트 — play-area 안에서만 수집
function attachListeners(playArea) {
    // 마우스 이동 (100ms 샘플링 — ai01 과 동일)
    playArea.addEventListener('pointermove', (e) => {
        if (!logData) return;
        const now = Date.now();
        if (now - lastMouseMoveTime < 100) return;
        lastMouseMoveTime = now;

        const rect = playArea.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const relTime = stageStartTime ? now - stageStartTime : 0;
        
        mouseTrajectory.push([
            Math.round(x),
            Math.round(y),
            relTime,
            (x / rect.width).toFixed(4),
            (y / rect.height).toFixed(4)
        ]);
    });

    playArea.addEventListener('pointerdown', () => {
        lastMouseDownTime = Date.now();
    });

    playArea.addEventListener('pointerup', (e) => {
        if (!logData) return;
        const rect = playArea.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const clickDuration = lastMouseDownTime > 0 ? Date.now() - lastMouseDownTime : 0;
        
        clicks.push({
            x: Math.round(x),
            y: Math.round(y),
            nx: (x / rect.width).toFixed(4),
            ny: (y / rect.height).toFixed(4),
            timestamp: stageStartTime ? Date.now() - stageStartTime : 0,
            is_trusted: e.isTrusted,
            duration: clickDuration,
            button: e.button
        });
    });

    // 키보드 (Q W E R A S D F) — 클릭처럼 처리
    document.addEventListener('keydown', (e) => {
        if (!logData) return;
        const validKeys = ['q', 'w', 'e', 'r', 'a', 's', 'd', 'f'];
        if (!validKeys.includes(e.key.toLowerCase())) return;
        
        // 키보드 입력은 별도 추적 — clicks 에 가상 좌표로 추가 (ai01 호환 단순화)
        const keyTime = stageStartTime ? Date.now() - stageStartTime : 0;
        // x=-1 로 표시해서 키보드임을 알 수 있게
        clicks.push({
            x: -1,
            y: -1,
            nx: '0.0000',
            ny: '0.0000',
            timestamp: keyTime,
            is_trusted: e.isTrusted,
            duration: 0,
            button: 0,
            key: e.key.toLowerCase()
        });
    });
}

// 통계 조회 (UI 업데이트용)
function getStats() {
    return {
        clicks: clicks.filter(c => c.x >= 0).length,
        keys: clicks.filter(c => c.x === -1).length,
        mouseMoves: mouseTrajectory.length,
        elapsedSec: stageStartTime ? Math.round((Date.now() - stageStartTime) / 1000) : 0
    };
}

// 전역 노출
window.SenSaCollector = {
    start: startCollection,
    end: endCollection,
    attachListeners: attachListeners,
    getStats: getStats
};
