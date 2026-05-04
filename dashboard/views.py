"""dashboard/views.py — 관리자 대시보드 뷰"""
import json
from datetime import timedelta

from django.contrib.auth.decorators import login_required
from django.db.models import Count, Avg, Max, Q
from django.http import JsonResponse
from django.shortcuts import render, get_object_or_404, redirect
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST, require_GET

from collector.models import TestUser, Session
from detector.models import MacroAlert, AnalysisReport


# ═══════════════════════════════════════════════════════════
# 메인 대시보드
# ═══════════════════════════════════════════════════════════

@login_required
def dashboard_home(request):
    """메인 대시보드 — 종합 현황"""
    
    # 최근 24시간 데이터
    since = timezone.now() - timedelta(hours=24)
    recent_sessions = Session.objects.filter(started_at__gte=since)
    
    # 통계
    stats = _compute_stats(recent_sessions)
    
    # 의심 유저 (위험 점수 0.5+ 인 세션을 가진 유저)
    suspicious_users = _get_suspicious_users(limit=10)
    
    # 최근 알람 (확인 안 된 것 우선)
    recent_alerts = MacroAlert.objects.select_related('session__user')\
        .filter(created_at__gte=since)\
        .order_by('is_acknowledged', '-created_at')[:15]
    
    return render(request, 'dashboard/home.html', {
        'stats': stats,
        'suspicious_users': suspicious_users,
        'recent_alerts': recent_alerts,
    })


@login_required
@require_GET
def stats_api(request):
    """대시보드 자동 갱신용 — 통계 JSON"""
    since = timezone.now() - timedelta(hours=24)
    recent_sessions = Session.objects.filter(started_at__gte=since)
    stats = _compute_stats(recent_sessions)
    return JsonResponse(stats)


# ═══════════════════════════════════════════════════════════
# 유저 관리
# ═══════════════════════════════════════════════════════════

@login_required
def user_list(request):
    """유저 목록 (점수 정렬)"""
    
    # 각 유저의 최고 점수 + 세션 수 + 최근 활동
    users = TestUser.objects.annotate(
        max_score=Max('sessions__risk_score'),
        avg_score=Avg('sessions__risk_score'),
        session_count=Count('sessions'),
        last_active=Max('sessions__started_at'),
        suspicious_count=Count('sessions', filter=Q(sessions__risk_score__gte=0.5)),
    ).order_by('-max_score', '-last_active')
    
    # 필터
    filter_type = request.GET.get('filter', 'all')
    if filter_type == 'suspicious':
        users = users.filter(max_score__gte=0.5)
    elif filter_type == 'banned':
        users = users.filter(is_banned=True)
    elif filter_type == 'macro':
        users = users.filter(is_macro=True)
    
    return render(request, 'dashboard/user_list.html', {
        'users': users[:200],  # 200명까지
        'filter_type': filter_type,
        'total_count': TestUser.objects.count(),
        'suspicious_count': TestUser.objects.filter(sessions__risk_score__gte=0.5).distinct().count(),
        'banned_count': TestUser.objects.filter(is_banned=True).count(),
    })


@login_required
def user_detail(request, user_id):
    """유저 상세 — 모든 세션 + 알람 이력"""
    user = get_object_or_404(TestUser, pk=user_id)
    
    sessions = user.sessions.order_by('-started_at')
    alerts = MacroAlert.objects.filter(session__user=user).order_by('-created_at')
    reports = AnalysisReport.objects.filter(session__user=user).order_by('-requested_at')
    
    # 점수 추이 (최근 20세션)
    score_history = list(sessions.exclude(risk_score__isnull=True)\
        .order_by('started_at')\
        .values('flow_id', 'started_at', 'risk_score', 'decision')[:20])
    
    return render(request, 'dashboard/user_detail.html', {
        'target_user': user,
        'sessions': sessions[:50],
        'alerts': alerts[:20],
        'reports': reports[:10],
        'score_history_json': json.dumps([{
            'time': s['started_at'].strftime('%H:%M'),
            'score': s['risk_score'],
            'decision': s['decision'],
        } for s in score_history]),
    })


@login_required
@csrf_exempt
@require_POST
def user_ban_api(request, user_id):
    """유저 차단"""
    user = get_object_or_404(TestUser, pk=user_id)
    data = json.loads(request.body) if request.body else {}
    reason = data.get('reason', '관리자 판단')
    
    user.is_banned = True
    user.ban_reason = reason
    user.banned_at = timezone.now()
    user.save()
    
    return JsonResponse({'ok': True, 'message': f'{user.username} 차단됨'})


@login_required
@csrf_exempt
@require_POST
def user_unban_api(request, user_id):
    """유저 차단 해제"""
    user = get_object_or_404(TestUser, pk=user_id)
    user.is_banned = False
    user.ban_reason = ''
    user.banned_at = None
    user.save()
    
    return JsonResponse({'ok': True, 'message': f'{user.username} 차단 해제'})


# ═══════════════════════════════════════════════════════════
# 세션 관리
# ═══════════════════════════════════════════════════════════

@login_required
def session_list(request):
    """세션 목록 (점수 높은 순)"""
    sessions = Session.objects.select_related('user')\
        .filter(analyzed_at__isnull=False)\
        .order_by('-risk_score', '-started_at')[:200]
    
    return render(request, 'dashboard/session_list.html', {
        'sessions': sessions,
    })


@login_required
def session_detail(request, flow_id):
    """세션 상세 — mouse trajectory 시각화"""
    session = get_object_or_404(Session, flow_id=flow_id)
    
    # 로그 파일 로드
    log_data = None
    trajectory = []
    clicks = []
    
    if session.log_file_path:
        from pathlib import Path
        log_path = Path(session.log_file_path)
        if log_path.exists():
            log_data = json.loads(log_path.read_text(encoding='utf-8'))
            board_stage = log_data.get('stages', {}).get('board', {})
            trajectory = board_stage.get('mouse_trajectory', [])
            clicks = board_stage.get('clicks', [])
    
    return render(request, 'dashboard/session_detail.html', {
        'session': session,
        'log': log_data,
        'trajectory_json': json.dumps(trajectory),
        'clicks_json': json.dumps(clicks),
        'top_features': session.top_features or [],
    })


# ═══════════════════════════════════════════════════════════
# 알람 관리
# ═══════════════════════════════════════════════════════════

@login_required
def alert_list(request):
    """알람 목록"""
    alerts = MacroAlert.objects.select_related('session__user')\
        .order_by('is_acknowledged', '-created_at')[:200]
    
    unack_count = MacroAlert.objects.filter(is_acknowledged=False).count()
    
    return render(request, 'dashboard/alert_list.html', {
        'alerts': alerts,
        'unack_count': unack_count,
    })


@login_required
@csrf_exempt
@require_POST
def alert_acknowledge_api(request, alert_id):
    """알람 확인 처리"""
    alert = get_object_or_404(MacroAlert, pk=alert_id)
    alert.is_acknowledged = True
    alert.acknowledged_by = request.user
    alert.acknowledged_at = timezone.now()
    alert.save()
    return JsonResponse({'ok': True})


# ═══════════════════════════════════════════════════════════
# 헬퍼
# ═══════════════════════════════════════════════════════════

def _compute_stats(sessions_qs):
    """통계 계산"""
    total = sessions_qs.count()
    analyzed = sessions_qs.exclude(risk_score__isnull=True)
    
    high_risk = analyzed.filter(risk_score__gte=0.7).count()
    medium_risk = analyzed.filter(risk_score__gte=0.5, risk_score__lt=0.7).count()
    low_risk = analyzed.filter(risk_score__lt=0.5).count()
    
    decision_breakdown = analyzed.values('decision').annotate(count=Count('id'))
    
    return {
        'total_sessions': total,
        'analyzed_count': analyzed.count(),
        'high_risk': high_risk,
        'medium_risk': medium_risk,
        'low_risk': low_risk,
        'unique_users': sessions_qs.values('user').distinct().count(),
        'banned_users': TestUser.objects.filter(is_banned=True).count(),
        'unacknowledged_alerts': MacroAlert.objects.filter(is_acknowledged=False).count(),
        'decision_breakdown': {item['decision']: item['count'] for item in decision_breakdown},
    }


def _get_suspicious_users(limit=10):
    """의심 유저 (점수 높은 순)"""
    return TestUser.objects.annotate(
        max_score=Max('sessions__risk_score'),
        last_session=Max('sessions__started_at'),
    ).filter(max_score__gte=0.5).order_by('-max_score')[:limit]



# ═══════════════════════════════════════════════════════════
# AI 보고서 (Step 3.5)
# ═══════════════════════════════════════════════════════════

@login_required
@csrf_exempt
@require_POST
def generate_report_api(request, flow_id):
    """AI 보고서 생성 — POST /dashboard/api/sessions/<flow_id>/report/"""
    session = get_object_or_404(Session, flow_id=flow_id)

    if not session.analyzed_at:
        return JsonResponse({"ok": False, "error": "세션이 아직 분석되지 않았습니다"}, status=400)

    try:
        from detector.services import generate_ai_report

        result = generate_ai_report(session)

        # AnalysisReport 모델에 저장 (또는 업데이트)
        report, created = AnalysisReport.objects.update_or_create(
            session=session,
            defaults={
                "requested_by": request.user,
                "report_text": result["markdown_report"],
                "report_summary": (result["ui_fields"].get("status_title_ko", "")
                                   + " · " + str(result["ui_fields"].get("bot_score", {}).get("value", 0))
                                   + "/100"),
            }
        )

        return JsonResponse({
            "ok": True,
            "created": created,
            "report_id": report.pk,
            "markdown_report": result["markdown_report"],
            "ui_fields": result["ui_fields"],
            "used_llm": result["used_llm"],
            "reason": result["reason"],
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({
            "ok": False,
            "error": f"{type(e).__name__}: {str(e)}",
        }, status=500)


@login_required
@require_GET
def get_report_api(request, flow_id):
    """기존 보고서 조회 — GET /dashboard/api/sessions/<flow_id>/report/get/"""
    session = get_object_or_404(Session, flow_id=flow_id)
    report = AnalysisReport.objects.filter(session=session).order_by("-requested_at").first()

    if not report:
        return JsonResponse({"ok": False, "error": "보고서 없음"}, status=404)

    return JsonResponse({
        "ok": True,
        "report_id": report.pk,
        "report_text": report.report_text,
        "report_summary": report.report_summary,
        "requested_by": report.requested_by.username if report.requested_by else None,
        "requested_at": report.requested_at.isoformat(),
        "final_decision": report.final_decision,
        "decision_note": report.decision_note,
    })
