from django.contrib import admin
from .models import TestUser, Session


@admin.register(TestUser)
class TestUserAdmin(admin.ModelAdmin):
    list_display = ['username', 'email', 'is_macro', 'is_banned', 'created_at']
    list_filter = ['is_macro', 'is_banned']
    search_fields = ['username', 'email']
    readonly_fields = ['created_at']


@admin.register(Session)
class SessionAdmin(admin.ModelAdmin):
    list_display = ['flow_id', 'user', 'decision', 'risk_score', 'event_count', 'started_at']
    list_filter = ['decision', 'analyzed_at']
    search_fields = ['flow_id', 'user__username']
    readonly_fields = ['flow_id', 'session_id', 'started_at', 'ended_at', 'duration_ms',
                       'log_file_path', 'risk_score', 'model_score', 'rule_score',
                       'top_features', 'soft_rules_triggered', 'hard_rules_triggered',
                       'analyzed_at', 'event_count', 'click_count']
