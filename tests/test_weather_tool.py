"""天气查询工具 slow_lookup 的离线单元测试（mock 网络，覆盖主源/备源/城市提取/异常处理）。"""
from __future__ import annotations

import urllib.error

import pytest

from agent import tools


def test_normalize_city_query():
    assert tools.normalize_city_query("请帮我查一下北京今天天气？") == "北京"
    assert tools.normalize_city_query("上海天气预报") == "上海"
    assert tools.normalize_city_query("Tokyo weather") == "Tokyo"
    assert tools.normalize_city_query("   ") == ""


def test_slow_lookup_open_meteo_success_and_progress(monkeypatch):
    def fake_get_json(url: str, *, timeout: float):  # noqa: ARG001
        if "geocoding-api.open-meteo.com" in url:
            return {
                "results": [
                    {
                        "name": "北京",
                        "admin1": "北京市",
                        "country": "中国",
                        "latitude": 39.9042,
                        "longitude": 116.4074,
                    }
                ]
            }
        if "api.open-meteo.com" in url:
            return {
                "timezone": "Asia/Shanghai",
                "current": {
                    "time": "2026-12-28T11:00",
                    "temperature_2m": 3.5,
                    "apparent_temperature": 0.2,
                    "relative_humidity_2m": 42,
                    "weather_code": 0,
                    "wind_speed_10m": 12.6,
                    "wind_direction_10m": 350,
                },
                "daily": {
                    "time": ["2026-12-28", "2026-12-29", "2026-12-30"],
                    "weather_code": [0, 2, 71],
                    "temperature_2m_min": [-5.0, -4.0, -7.0],
                    "temperature_2m_max": [5.0, 4.0, 1.0],
                    "precipitation_probability_max": [0, 10, 60],
                },
            }
        raise AssertionError(f"unexpected url: {url}")

    events: list[dict] = []
    monkeypatch.setattr(tools, "_http_get_json", fake_get_json)
    monkeypatch.setattr(tools, "get_stream_writer", lambda: events.append)

    out = tools.slow_lookup.invoke({"query": "查一下北京天气"})

    assert "北京 · 北京市 · 中国" in out
    assert "晴" in out
    assert "3.5°C" in out
    assert "北风 12.6 km/h" in out
    assert "2026-12-30：小雪" in out
    assert "Open-Meteo" in out
    assert len(events) == 3
    assert [e["step"] for e in events] == [1, 2, 3]


def test_slow_lookup_falls_back_to_wttr_when_open_meteo_fails(monkeypatch):
    def fake_get_json(url: str, *, timeout: float):  # noqa: ARG001
        if "open-meteo.com" in url:
            raise urllib.error.URLError("network unreachable")
        if "wttr.in" in url:
            return {
                "nearest_area": [
                    {"areaName": [{"value": "Shanghai"}], "country": [{"value": "China"}]}
                ],
                "current_condition": [
                    {
                        "localObsDateTime": "2026-12-28 11:00 AM",
                        "temp_C": "10",
                        "FeelsLikeC": "8",
                        "humidity": "55",
                        "windspeedKmph": "14",
                        "lang_zh": [{"value": "多云"}],
                    }
                ],
                "weather": [
                    {"date": "2026-12-28", "mintempC": "4", "maxtempC": "12"},
                ],
            }
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(tools, "_http_get_json", fake_get_json)

    out = tools.slow_lookup.invoke({"query": "上海"})
    assert "Shanghai · China" in out
    assert "多云" in out
    assert "10°C" in out
    assert "wttr.in" in out


def test_slow_lookup_graceful_error_when_all_providers_fail(monkeypatch):
    def fake_get_json(url: str, *, timeout: float):  # noqa: ARG001
        raise TimeoutError("timed out")

    monkeypatch.setattr(tools, "_http_get_json", fake_get_json)

    out = tools.slow_lookup.invoke({"query": "火星基地"})
    assert "暂时无法查询「火星基地」的实时天气" in out
    assert "TimeoutError" in out


def test_slow_lookup_rejects_empty_query():
    out = tools.slow_lookup.invoke({"query": "   "})
    assert "未提供有效的城市名称" in out
