# Macro Detector

매크로(자동화 봇) 탐지 시스템 — Django + One-Class SVM

## 주요 기능

- 🖱️ **데이터 수집**: 클릭 보드 페이지에서 마우스/키보드 이벤트 수집
- 🤖 **ML 분석**: One-Class SVM (109 feature) 기반 자동 판정
- 📊 **관리자 대시보드** (SenSa 백오피스 스타일):
  - 실시간 현황 (24시간 통계)
  - 유저 관리 (점수 정렬, 차단/해제)
  - 세션 분석 (마우스 궤적 시각화)
  - 매크로 알람 피드
  - AI 분석 보고서 자동 생성

## 기술 스택

- Django 5.0 + DRF
- scikit-learn (One-Class SVM)
- Vanilla JS + Canvas

## 설치

```bash
git clone https://github.com/macro-detector-team/macro-detector.git
cd macro-detector

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

## 사용법

- **데이터 수집**: http://127.0.0.1:8000/collector/play/
- **관리자 대시보드**: http://127.0.0.1:8000/dashboard/
- **Django admin**: http://127.0.0.1:8000/admin/

## 크레딧

- ML 모델: ai01-3rd-3team
- UI 디자인: SenSa 백오피스 베이스

## 라이선스

내부 팀 프로젝트
