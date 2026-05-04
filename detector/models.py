"""
detector/models.py — 매크로 알람 + AI 분석 보고서
"""
from django.db import models
from django.contrib.auth.models import User


class MacroAlert(models.Model):
    """의심 사용자 알람 — risk_score 가 높을 때 자동 생성"""

    LEVEL_CHOICES = [
        ('info', '정보'),
        ('warning', '주의'),
        ('danger', '위험'),
    ]

    session = models.OneToOneField(
        'collector.Session',
        on_delete=models.CASCADE,
        related_name='alert',
        verbose_name="세션"
    )
    
    level = models.CharField(max_length=10, choices=LEVEL_CHOICES, verbose_name="위험 등급")
    message = models.CharField(max_length=300, verbose_name="알람 메시지")
    
    is_acknowledged = models.BooleanField(default=False, verbose_name="확인됨")
    acknowledged_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name='acked_alerts',
        verbose_name="확인 관리자"
    )
    acknowledged_at = models.DateTimeField(null=True, blank=True)
    
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "매크로 알람"
        verbose_name_plural = "매크로 알람"
        ordering = ['-created_at']

    def __str__(self):
        return f"[{self.get_level_display()}] {self.message}"


class AnalysisReport(models.Model):
    """AI 분석 보고서 — 관리자가 의뢰하면 LLM 으로 생성"""

    DECISION_CHOICES = [
        ('pending', '검토 중'),
        ('cleared', '무혐의'),
        ('warning', '경고'),
        ('temp_ban', '일시 정지'),
        ('perm_ban', '영구 정지'),
    ]

    session = models.ForeignKey(
        'collector.Session',
        on_delete=models.CASCADE,
        related_name='reports',
        verbose_name="세션"
    )

    requested_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        related_name='requested_reports',
        verbose_name="의뢰 관리자"
    )
    requested_at = models.DateTimeField(auto_now_add=True)

    # AI 보고서 내용
    report_text = models.TextField(blank=True, verbose_name="보고서 내용")
    report_summary = models.CharField(max_length=500, blank=True, verbose_name="요약")
    
    # 관리자 결정
    final_decision = models.CharField(
        max_length=20,
        choices=DECISION_CHOICES,
        default='pending',
        verbose_name="최종 결정"
    )
    decided_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True, blank=True,
        related_name='decided_reports',
        verbose_name="결정 관리자"
    )
    decided_at = models.DateTimeField(null=True, blank=True)
    decision_note = models.TextField(blank=True, verbose_name="결정 사유")

    class Meta:
        verbose_name = "AI 분석 보고서"
        verbose_name_plural = "AI 분석 보고서"
        ordering = ['-requested_at']

    def __str__(self):
        return f"리포트 #{self.pk} — {self.session}"
