"""
core/urls.py — 메인 URL 라우팅
"""
from django.contrib import admin
from django.urls import path, include
from django.shortcuts import redirect


def home_redirect(request):
    """홈 → /collector/play/ 로 리다이렉트"""
    return redirect('/collector/play/')


urlpatterns = [
    # 홈
    path('', home_redirect, name='home'),
    
    # Django admin
    path('admin/', admin.site.urls),
    
    # 데이터 수집
    path('collector/', include('collector.urls')),
    
    # 관리자 대시보드
    path('dashboard/', include('dashboard.urls')),
]
