"""
collector/urls.py — 데이터 수집 라우팅
"""
from django.urls import path
from . import views

app_name = 'collector'

urlpatterns = [
    # 페이지
    path('play/', views.play_page, name='play'),
    
    # API (ai01 호환)
    path('api/sessions/', views.create_session_api, name='api-create-session'),
    path('api/sessions/<str:flow_id>/', views.session_detail_api, name='api-session-detail'),
    path('api/logs/', views.upload_log_api, name='api-upload-log'),
]
