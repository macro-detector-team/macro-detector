"""
detector/services.py — Django 와 ai01 ML 시스템의 깔끔한 인터페이스

핵심 함수:
- analyze_log_file(log_path) — 로그 파일 → 점수/판정
- analyze_log_dict(log_dict) — 로그 dict → 점수/판정 (메모리)
- get_threshold_info() — 현재 임계치 조회
"""
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import asdict

import joblib

# Django settings
from django.conf import settings


# ═══════════════════════════════════════════════════════════
# 경로 설정 — sys.path 에 detector/ 추가하여 ml.* import 가능하게
# ═══════════════════════════════════════════════════════════

DETECTOR_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = DETECTOR_DIR / "artifacts" / "active"

if str(DETECTOR_DIR) not in sys.path:
    sys.path.insert(0, str(DETECTOR_DIR))

# ML 모듈 import (sys.path 추가 후)
from ml.serving.risk_scorer import score_one, resolve_thresholds, ScoreResult
from ml.features.feature_pipeline import extract_browser_features


# ═══════════════════════════════════════════════════════════
# 모델 / 임계치 / 파라미터 (싱글톤 — 한 번만 로드)
# ═══════════════════════════════════════════════════════════

_loaded_artifacts: Optional[Dict[str, Any]] = None


def _load_artifacts() -> Dict[str, Any]:
    """학습된 모델 + 파라미터 + 임계치를 한 번만 로드 (싱글톤)."""
    global _loaded_artifacts
    if _loaded_artifacts is not None:
        return _loaded_artifacts

    params_path = ARTIFACTS_DIR / "human_model_params.json"
    thresholds_path = ARTIFACTS_DIR / "human_model_thresholds.json"
    model_path = ARTIFACTS_DIR / "human_model_oneclass_svm.joblib"

    if not params_path.exists():
        raise FileNotFoundError(f"params 파일 없음: {params_path}")
    if not thresholds_path.exists():
        raise FileNotFoundError(f"thresholds 파일 없음: {thresholds_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"model 파일 없음: {model_path}")

    # JSON 로드 (UTF-8 BOM 처리)
    params = json.loads(params_path.read_text(encoding="utf-8-sig"))
    thresholds_raw = json.loads(thresholds_path.read_text(encoding="utf-8"))
    thresholds = resolve_thresholds(thresholds_raw, None, None)

    # sklearn 버전 경고 숨김 (1.7.2 → 1.8.0 호환성)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_artifact = joblib.load(model_path)

    _loaded_artifacts = {
        "params": params,
        "thresholds": thresholds,
        "model_artifact": model_artifact,
        "thresholds_raw": thresholds_raw,
    }
    return _loaded_artifacts


# ═══════════════════════════════════════════════════════════
# 공개 API
# ═══════════════════════════════════════════════════════════

def analyze_log_file(log_path: Path) -> Dict[str, Any]:
    """로그 파일 (.json) 을 분석해서 점수/판정 반환.

    Returns:
        {
            'flow_id': str,
            'decision': 'allow' | 'challenge' | 'block',
            'risk_score': float,         # 0~1
            'model_score': float,        # 0~1
            'rule_score': float,         # 0~1
            'top_features': List[str],
            'soft_rules_triggered': List[str],
            'hard_rules_triggered': List[str],
            'review_required': bool,
            'block_recommended': bool,
        }
    """
    if isinstance(log_path, str):
        log_path = Path(log_path)
    if not log_path.exists():
        raise FileNotFoundError(f"로그 파일 없음: {log_path}")

    artifacts = _load_artifacts()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result: ScoreResult = score_one(
            browser_path=log_path,
            params=artifacts["params"],
            model_artifact=artifacts["model_artifact"],
            server_log=None,
            server_index=None,
            thresholds=artifacts["thresholds"],
            w_rule=0.2,
            w_model=0.8,
            block_automation=False,
        )

    return _result_to_dict(result)


def analyze_log_dict(log_dict: Dict[str, Any]) -> Dict[str, Any]:
    """로그 dict 를 분석 (파일로 저장하지 않고 메모리에서 처리).

    내부적으로는 임시 파일 생성 후 analyze_log_file 호출.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as f:
        json.dump(log_dict, f, ensure_ascii=False)
        tmp_path = Path(f.name)

    try:
        return analyze_log_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def get_threshold_info() -> Dict[str, Any]:
    """현재 활성 임계치 정보 조회."""
    artifacts = _load_artifacts()
    return {
        "allow_below": artifacts["thresholds"]["allow"],
        "challenge_below": artifacts["thresholds"]["challenge"],
        "raw_thresholds": artifacts["thresholds_raw"],
        "model_type": artifacts["params"].get("model_type"),
        "feature_count": len(artifacts["params"].get("feature_order", [])),
    }


def get_feature_names() -> list:
    """학습된 모델의 feature 순서 (109개)."""
    artifacts = _load_artifacts()
    return list(artifacts["params"].get("feature_order", []))


def extract_features_from_log(log_dict: Dict[str, Any]) -> Dict[str, float]:
    """로그 dict 에서 feature 추출 (디버깅 용도)."""
    return extract_browser_features(log_dict)


# ═══════════════════════════════════════════════════════════
# 헬퍼
# ═══════════════════════════════════════════════════════════

def _result_to_dict(result: ScoreResult) -> Dict[str, Any]:
    """ScoreResult dataclass → dict (Django 친화적)."""
    return {
        "flow_id": result.flow_id,
        "decision": result.decision,
        "risk_score": float(result.risk_score),
        "model_score": float(result.model_score),
        "rule_score": float(result.rule_score),
        "top_features": result.model_top_features.split("|") if result.model_top_features else [],
        "soft_rules_triggered": result.soft_rules_triggered.split("|") if result.soft_rules_triggered else [],
        "hard_rules_triggered": result.hard_rules_triggered.split("|") if result.hard_rules_triggered else [],
        "hard_action": result.hard_action,
        "review_required": result.review_required,
        "block_recommended": result.block_recommended,
    }



# ═══════════════════════════════════════════════════════════
# AI 분석 보고서 (Step 3.5)
# ═══════════════════════════════════════════════════════════

def generate_ai_report(session) -> Dict[str, Any]:
    """세션에 대한 AI 분석 보고서 생성.

    ai01 의 build_admin_reports.py 의 generate_llm_report_payload() 호출.
    LLM API 키 없으면 자동으로 룰 기반 폴백 보고서 사용.

    Args:
        session: collector.Session 인스턴스

    Returns:
        {
            'markdown_report': str,           # 마크다운 보고서 텍스트
            'ui_fields': dict,                # UI 표시용 필드
            'used_llm': bool,                 # LLM 사용 여부
            'reason': str,                    # LLM 안 썼으면 사유
        }
    """
    if not session.log_file_path:
        raise ValueError("세션에 로그 파일이 없습니다")

    log_path = Path(session.log_file_path)
    if not log_path.exists():
        raise FileNotFoundError(f"로그 파일 없음: {log_path}")

    # ai01 의 보고서 함수 import
    from ml.reporting.build_admin_reports import (
        generate_llm_report_payload,
        build_ui_fields_fallback,
        build_markdown_report_fallback,
        score_level_from_ratio,
    )

    # report_seed 구성 — Django Session → ai01 형식으로 변환
    report_seed = _build_report_seed(session, log_path)

    # 보고서 생성 (LLM 가능하면 사용, 아니면 폴백)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            payload = generate_llm_report_payload(report_seed=report_seed)

        return {
            "markdown_report": payload.get("markdown_report", ""),
            "ui_fields": payload.get("ui_fields", {}),
            "used_llm": payload.get("used", False),
            "reason": payload.get("reason", ""),
        }
    except Exception as e:
        # LLM 호출 자체 실패 시 폴백 직접 호출
        ui_fields = build_ui_fields_fallback(report_seed)
        risk = float(report_seed.get("risk_summary", {}).get("total_score", 0.0))
        markdown = build_markdown_report_fallback(
            report_seed=report_seed,
            ui_fields=ui_fields,
            summary_ko="",
            suspicion_level=score_level_from_ratio(risk),
        )
        return {
            "markdown_report": markdown,
            "ui_fields": ui_fields,
            "used_llm": False,
            "reason": f"fallback_after_error: {type(e).__name__}",
        }


def _build_report_seed(session, log_path: Path) -> Dict[str, Any]:
    """Django Session → ai01 의 report_seed 형식으로 변환."""

    # 로그 파일 읽기
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    metadata = log_data.get("metadata", {})

    # Feature 추출 (109개)
    features = extract_browser_features(log_data)

    # Top features → top_feature_contributions 형식으로 변환
    top_features = session.top_features or []
    top_feature_contributions = []
    for feat_name in top_features[:5]:
        if feat_name in features:
            top_feature_contributions.append({
                "feature": feat_name,
                "value": float(features[feat_name]),
                "normal_mean": 0.0,  # 정확한 값은 학습된 모델에서 가져와야 함
                "contribution": 0.0,
            })

    # 행동 증거 (behavior_evidence)
    behavior_evidence = []
    if session.click_count > 0 and session.duration_ms > 0:
        clicks_per_sec = session.click_count / (session.duration_ms / 1000.0)
        if clicks_per_sec > 2.0:
            behavior_evidence.append({
                "description": f"초당 클릭 수가 비정상적으로 높음 ({clicks_per_sec:.1f} clicks/sec)",
                "metric": "clicks_per_sec",
                "value": round(clicks_per_sec, 2),
            })

    # Soft/Hard 룰
    for rule in (session.soft_rules_triggered or []):
        behavior_evidence.append({
            "description": f"소프트 규칙 발동: {rule}",
            "metric": "soft_rule",
            "value": rule,
        })
    for rule in (session.hard_rules_triggered or []):
        behavior_evidence.append({
            "description": f"하드 규칙 발동: {rule}",
            "metric": "hard_rule",
            "value": rule,
        })

    # UI metric seed
    speed_variability_pct = float(features.get("perf_speed_variability_pct", 0.0))
    path_curvature_rad = float(features.get("perf_mouse_curvature_rad", 0.0))
    hover_sections_count = int(features.get("perf_hover_count", 0))

    # 브라우저 컨텍스트
    browser_context = {
        "user_agent": metadata.get("browser_info", {}).get("userAgent", ""),
        "platform": metadata.get("browser_info", {}).get("platform", ""),
        "webdriver": metadata.get("browser_info", {}).get("webdriver", False),
        "stage_summary": {
            "board": {
                "duration_ms": session.duration_ms,
                "click_count": session.click_count,
                "event_count": session.event_count,
            }
        },
        "event_stream_count": session.event_count,
        "network_request_count": 0,
    }

    return {
        "report_identity": {
            "report_id": session.flow_id,
            "target_masked_user": session.user.username,  # 매크로 탐지에서는 마스킹 안 함
        },
        "decision": session.decision,
        "risk_summary": {
            "total_score": float(session.risk_score or 0.0),
            "model_score": float(session.model_score or 0.0),
            "rule_score": float(session.rule_score or 0.0),
        },
        "behavior_evidence": behavior_evidence,
        "model_evidence": {
            "top_features": top_features,
            "top_feature_contributions": top_feature_contributions,
        },
        "request_context": {
            "user_email": metadata.get("user_email", ""),
            "ip": metadata.get("user_ip", ""),
            "performance_id": metadata.get("performance_id", ""),
        },
        "ui_metric_seed": {
            "speed_variability_pct": speed_variability_pct,
            "path_curvature_rad": path_curvature_rad,
            "hover_sections_count": hover_sections_count,
        },
        "browser_context": browser_context,
    }
