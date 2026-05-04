"""
collector/views.py — 데이터 수집 페이지 + API
"""
import json
import secrets
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse, Http404
from django.shortcuts import render, get_object_or_404
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .models import TestUser, Session


# ═══════════════════════════════════════════════════════════
# 페이지
# ═══════════════════════════════════════════════════════════

def play_page(request):
    """클릭 보드 페이지"""
    # 임의 username 추천 (사용자가 직접 수정 가능)
    suggested_username = f"user_{secrets.token_hex(3)}"
    return render(request, 'collector/play.html', {
        'suggested_username': suggested_username,
    })


# ═══════════════════════════════════════════════════════════
# API
# ═══════════════════════════════════════════════════════════

@csrf_exempt
@require_POST
def create_session_api(request):
    """세션 생성 — JS 가 페이지 로드 시 호출.

    Request body: {"username": "user_abc123"}
    Response: {"flow_id": "...", "session_id": "..."}
    """
    try:
        data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"error": "잘못된 JSON"}, status=400)

    username = (data.get('username') or '').strip()
    if not username:
        return JsonResponse({"error": "username 이 비어있음"}, status=400)

    # 사용자 생성/조회
    user, _ = TestUser.objects.get_or_create(username=username)
    
    if user.is_banned:
        return JsonResponse({
            "error": "이 사용자는 차단되었습니다.",
            "reason": user.ban_reason,
        }, status=403)

    # ai01 형식의 flow_id 생성
    today = timezone.now().strftime('%Y%m%d')
    flow_id = f"flow_{today}_{secrets.token_hex(3)}"
    session_id = f"sess_{secrets.token_hex(4)}"

    session = Session.objects.create(
        user=user,
        flow_id=flow_id,
        session_id=session_id,
    )

    return JsonResponse({
        "flow_id": session.flow_id,
        "session_id": session.session_id,
        "username": user.username,
    })


@csrf_exempt
@require_POST
def upload_log_api(request):
    """로그 업로드 — ai01 의 /api/logs 호환.

    Request body: 전체 ai01 형식 로그 (metadata + stages)
    """
    try:
        log_data = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"success": False, "error": "잘못된 JSON"}, status=400)

    metadata = log_data.get('metadata', {})
    flow_id = metadata.get('flow_id', '')
    
    if not flow_id:
        return JsonResponse({"success": False, "error": "flow_id 누락"}, status=400)

    # 세션 찾기 (없으면 생성 — sendBeacon 등으로 직접 들어올 수 있음)
    session = Session.objects.filter(flow_id=flow_id).first()
    if not session:
        # 익명 세션
        username = metadata.get('user_email', 'anonymous')
        user, _ = TestUser.objects.get_or_create(username=username)
        session = Session.objects.create(
            user=user,
            flow_id=flow_id,
            session_id=metadata.get('session_id', ''),
        )

    # 로그 파일로 저장 (ai01 ML 시스템과 호환되도록 .json 파일)
    log_dir = Path(settings.MEDIA_ROOT) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f'{flow_id}.json'
    log_path.write_text(json.dumps(log_data, ensure_ascii=False), encoding='utf-8')

    # 세션 정보 업데이트
    session.log_file_path = str(log_path)
    session.duration_ms = metadata.get('total_duration_ms', 0)
    session.ended_at = timezone.now()
    
    # 이벤트 카운트 (간단 집계)
    total_events = 0
    total_clicks = 0
    for stage_name, stage_data in log_data.get('stages', {}).items():
        clicks = stage_data.get('clicks', [])
        traj = stage_data.get('mouse_trajectory', [])
        total_clicks += len(clicks)
        total_events += len(clicks) + len(traj)
    session.event_count = total_events
    session.click_count = total_clicks
    session.save()

    # 즉시 분석 (작은 데이터라 동기 처리 가능)
    try:
        from detector.services import analyze_log_file
        result = analyze_log_file(log_path)

        session.decision = result['decision']
        session.risk_score = result['risk_score']
        session.model_score = result['model_score']
        session.rule_score = result['rule_score']
        session.top_features = result['top_features']
        session.soft_rules_triggered = result['soft_rules_triggered']
        session.hard_rules_triggered = result['hard_rules_triggered']
        session.analyzed_at = timezone.now()
        session.save()

        # 점수 기반 알람 생성 (간단 처리)
        if result['risk_score'] >= 0.5:
            _create_macro_alert(session)

        return JsonResponse({
            "success": True,
            "filename": log_path.name,
            "flow_id": flow_id,
            "decision": result['decision'],
            "risk_score": result['risk_score'],
            "model_score": result['model_score'],
        })
    except Exception as e:
        # 분석 실패해도 로그는 저장됨
        return JsonResponse({
            "success": True,
            "filename": log_path.name,
            "flow_id": flow_id,
            "analysis_error": str(e),
        })


@require_GET
def session_detail_api(request, flow_id):
    """세션 상세 조회 (분석 결과 포함)"""
    session = get_object_or_404(Session, flow_id=flow_id)
    return JsonResponse({
        "flow_id": session.flow_id,
        "username": session.user.username,
        "started_at": session.started_at.isoformat(),
        "ended_at": session.ended_at.isoformat() if session.ended_at else None,
        "duration_ms": session.duration_ms,
        "event_count": session.event_count,
        "click_count": session.click_count,
        "decision": session.decision,
        "risk_score": session.risk_score,
        "model_score": session.model_score,
        "rule_score": session.rule_score,
        "top_features": session.top_features,
        "soft_rules_triggered": session.soft_rules_triggered,
        "hard_rules_triggered": session.hard_rules_triggered,
        "analyzed_at": session.analyzed_at.isoformat() if session.analyzed_at else None,
    })


# ═══════════════════════════════════════════════════════════
# 헬퍼
# ═══════════════════════════════════════════════════════════

def _create_macro_alert(session):
    """매크로 알람 생성 (점수 0.5+ 일 때)"""
    from detector.models import MacroAlert
    
    if hasattr(session, 'alert'):
        return  # 이미 있음

    score = session.risk_score
    if score >= 0.7:
        level = 'danger'
        message = f"매우 의심스러운 행동 (점수 {score:.2f})"
    elif score >= 0.5:
        level = 'warning'
        message = f"의심 행동 감지 (점수 {score:.2f})"
    else:
        level = 'info'
        message = f"낮은 위험 감지 (점수 {score:.2f})"

    MacroAlert.objects.create(
        session=session,
        level=level,
        message=message,
    )
