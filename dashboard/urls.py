"""dashboard/urls.py — 관리자 대시보드 라우팅"""
from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    # 메인 대시보드
    path('', views.dashboard_home, name='home'),
    
    # 유저 관리
    path('users/', views.user_list, name='user-list'),
    path('users/<int:user_id>/', views.user_detail, name='user-detail'),
    path('api/users/<int:user_id>/ban/', views.user_ban_api, name='api-user-ban'),
    path('api/users/<int:user_id>/unban/', views.user_unban_api, name='api-user-unban'),
    
    # 세션 관리
    path('sessions/', views.session_list, name='session-list'),
    path('sessions/<str:flow_id>/', views.session_detail, name='session-detail'),
    
    # 알람 관리
    path('alerts/', views.alert_list, name='alert-list'),
    path('api/alerts/<int:alert_id>/ack/', views.alert_acknowledge_api, name='api-alert-ack'),
    
    # 실시간 데이터 (대시보드 자동 갱신용)
    path('api/stats/', views.stats_api, name='api-stats'),
    
    # AI 보고서
    path('api/sessions/<str:flow_id>/report/', views.generate_report_api, name='api-generate-report'),
    path('api/sessions/<str:flow_id>/report/get/', views.get_report_api, name='api-get-report'),
]
