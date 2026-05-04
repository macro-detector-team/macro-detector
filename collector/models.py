"""
collector/models.py — 테스트 사용자 + 클릭 세션
"""
import uuid
from django.db import models


class TestUser(models.Model):
    """매크로 탐지 대상 테스트 사용자.

    실제 서비스의 회원 가입 흐름은 단순화 — username 만 있으면 됨.
    """
    username = models.CharField(max_length=100, unique=True, verbose_name="사용자명")
    email = models.EmailField(blank=True, default="", verbose_name="이메일")
    
    # 라벨 (학습/평가용)
    is_macro = models.BooleanField(
        default=False,
        verbose_name="매크로 사용자",
        help_text="True 면 학습 데이터에서 매크로로 라벨링됨"
    )
    
    # 제재 상태
    is_banned = models.BooleanField(default=False, verbose_name="차단됨")
    ban_reason = models.CharField(max_length=200, blank=True, default="", verbose_name="차단 사유")
    banned_at = models.DateTimeField(null=True, blank=True, verbose_name="차단 일시")
    
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "테스트 사용자"
        verbose_name_plural = "테스트 사용자"
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.username}{' (차단)' if self.is_banned else ''}"


class Session(models.Model):
    """클릭 세션 — ai01 의 flow_id 와 1:1 매핑"""

    DECISION_CHOICES = [
        ('allow', '허용'),
        ('challenge', '검증'),
        ('block', '차단'),
        ('pending', '분석 중'),
    ]

    user = models.ForeignKey(
        TestUser, 
        on_delete=models.CASCADE, 
        related_name='sessions',
        verbose_name="사용자"
    )

    # ai01 호환 식별자
    flow_id = models.CharField(
        max_length=64, 
        unique=True, 
        verbose_name="Flow ID",
        help_text="ai01 의 metadata.flow_id"
    )
    session_id = models.CharField(
        max_length=64, 
        blank=True, 
        verbose_name="Session ID"
    )

    # 시간 정보
    started_at = models.DateTimeField(auto_now_add=True, verbose_name="시작 시각")
    ended_at = models.DateTimeField(null=True, blank=True, verbose_name="종료 시각")
    duration_ms = models.IntegerField(default=0, verbose_name="총 진행 시간 (ms)")

    # 로그 파일 (ai01 형식 raw json)
    log_file_path = models.CharField(
        max_length=500, 
        blank=True, 
        verbose_name="로그 파일 경로"
    )

    # ML 분석 결과 (ai01 risk_scorer 출력)
    decision = models.CharField(
        max_length=20, 
        choices=DECISION_CHOICES, 
        default='pending',
        verbose_name="판정"
    )
    risk_score = models.FloatField(null=True, blank=True, verbose_name="종합 위험도")
    model_score = models.FloatField(null=True, blank=True, verbose_name="모델 점수")
    rule_score = models.FloatField(null=True, blank=True, verbose_name="규칙 점수")
    
    # 상세 (JSON)
    top_features = models.JSONField(default=list, blank=True, verbose_name="주요 기여 Feature")
    soft_rules_triggered = models.JSONField(default=list, blank=True, verbose_name="발동된 소프트룰")
    hard_rules_triggered = models.JSONField(default=list, blank=True, verbose_name="발동된 하드룰")
    
    analyzed_at = models.DateTimeField(null=True, blank=True, verbose_name="분석 완료 시각")
    
    # 통계 (간이)
    event_count = models.IntegerField(default=0, verbose_name="총 이벤트 수")
    click_count = models.IntegerField(default=0, verbose_name="클릭 수")

    class Meta:
        verbose_name = "세션"
        verbose_name_plural = "세션"
        ordering = ['-started_at']
        indexes = [
            models.Index(fields=['decision', '-risk_score']),
            models.Index(fields=['user', '-started_at']),
            models.Index(fields=['analyzed_at']),
        ]

    def __str__(self):
        return f"{self.user.username} / {self.flow_id} [{self.get_decision_display()}]"

    @property
    def is_analyzed(self):
        return self.analyzed_at is not None

    @property
    def is_suspicious(self):
        """점수 기반 의심 여부"""
        if self.risk_score is None:
            return False
        return self.risk_score >= 0.5
