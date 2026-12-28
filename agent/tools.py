"""通用工具（非上下文管理相关）。

``slow_lookup`` 是真实联网查询实时天气与未来 3 天预报的工具，同时通过
``get_stream_writer()`` 推送分步进度（支撑 ``stream_mode='custom'`` 与前端实时进度条），
并在 ``HumanInTheLoopMiddleware`` 中登记为需人工审批的外部请求工具。

数据源（均免费、免 API Key、纯标准库 ``urllib`` 无额外依赖）：
  1. 主源：Open-Meteo Geocoding + Forecast API（支持中文城市名与未来 3 天预报）
  2. 备源：wttr.in JSON API（主源网络不可达或未命中时自动降级）
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from langchain.tools import tool
from langgraph.config import get_stream_writer

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 10.0
_USER_AGENT = "mineLangChain-WeatherTool/1.0"

_OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_WTTR_URL_TEMPLATE = "https://wttr.in/{city}?format=j1&lang=zh"

#: WMO 天气代码 → 中文描述
_WMO_CODES: dict[int, str] = {
    0: "晴",
    1: "晴间多云",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "小毛毛雨",
    53: "中等毛毛雨",
    55: "浓毛毛雨",
    56: "轻冻毛毛雨",
    57: "浓冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "轻冻雨",
    67: "强冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "米雪",
    80: "小阵雨",
    81: "中阵雨",
    82: "强阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "雷阵雨伴大冰雹",
}

_WIND_DIRS = ("北风", "东北风", "东风", "东南风", "南风", "西南风", "西风", "西北风")

#: 从自然语言查询中清理冗余词（如 "查一下北京今天天气" → "北京"）
_PREFIX_NOISE_RE = re.compile(
    r"^(?:请|帮我|麻烦|查一下|查询|看看|想知道|请问|现在|当前|今天|今日|明天|最近|未来几天|未来三天|\s)+"
)
_SUFFIX_NOISE_RE = re.compile(
    r"(?:的|今天|今日|明天|最近|未来|实时|当前|天气预报|天气情况|天气怎么样|天气如何|天气|气温|温度|预报|weather|forecast|\s|[？?！!。,.])+$",
    re.IGNORECASE,
)


def _weather_timeout() -> float:
    raw = (os.getenv("AGENT_WEATHER_TIMEOUT") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return _DEFAULT_TIMEOUT


def normalize_city_query(query: str) -> str:
    """从用户输入里提取干净的城市名，避免直接把整句拿去地理编码导致查无结果。"""
    cleaned = (query or "").strip()
    if not cleaned:
        return ""
    for _ in range(3):
        next_val = _PREFIX_NOISE_RE.sub("", cleaned).strip()
        next_val = _SUFFIX_NOISE_RE.sub("", next_val).strip()
        if next_val == cleaned:
            break
        cleaned = next_val
    return cleaned or (query or "").strip()


def _wmo_desc(code: Any) -> str:
    try:
        return _WMO_CODES.get(int(code), f"天气代码 {code}")
    except (TypeError, ValueError):
        return "未知"


def _wind_dir_desc(degrees: Any) -> str:
    try:
        deg = float(degrees) % 360.0
        idx = int((deg + 22.5) // 45) % 8
        return _WIND_DIRS[idx]
    except (TypeError, ValueError):
        return ""


def _http_get_json(url: str, *, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("天气接口返回了非 JSON 对象")
    return data


def _emit_progress(step: int, total: int, message: str, query: str) -> None:
    """推送流式进度；在无 LangGraph StreamWriter 的单测/直接调用场景下静默跳过。"""
    try:
        writer = get_stream_writer()
    except Exception:  # noqa: BLE001
        return
    if callable(writer):
        writer({"event": message, "step": step, "total": total, "query": query})


def _query_open_meteo(city: str, *, timeout: float, raw_query: str) -> str | None:
    """Open-Meteo 两步查询：1) 地理编码拿经纬度；2) 查实时 + 未来 3 天预报。"""
    _emit_progress(1, 3, f"解析城市坐标：{city}", raw_query)
    candidates = [city]
    if city.endswith(("市", "省", "区", "县")) and len(city) > 2:
        candidates.append(city[:-1])

    place: dict[str, Any] | None = None
    for candidate in candidates:
        geo_qs = urllib.parse.urlencode(
            {"name": candidate, "count": 1, "language": "zh", "format": "json"}
        )
        geo = _http_get_json(f"{_OPEN_METEO_GEOCODE_URL}?{geo_qs}", timeout=timeout)
        results = geo.get("results") or []
        if results and isinstance(results[0], dict):
            place = results[0]
            break

    if place is None:
        return None

    lat = place["latitude"]
    lon = place["longitude"]
    name_parts = [
        str(place.get("name") or city),
        str(place.get("admin1") or ""),
        str(place.get("country") or ""),
    ]
    # 去重拼接展示地名（如 "北京, 北京市, 中国" → "北京 · 中国"）
    location_label = " · ".join(
        dict.fromkeys(p.strip() for p in name_parts if p and p.strip())
    )

    _emit_progress(2, 3, f"获取实时天气：{location_label}", raw_query)
    fc_qs = urllib.parse.urlencode(
        {
            "latitude": lat,
            "longitude": lon,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "weather_code,wind_speed_10m,wind_direction_10m"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max"
            ),
            "timezone": "auto",
            "forecast_days": 3,
        }
    )
    forecast = _http_get_json(f"{_OPEN_METEO_FORECAST_URL}?{fc_qs}", timeout=timeout)
    cur = forecast.get("current") or {}
    daily = forecast.get("daily") or {}

    _emit_progress(3, 3, "整理天气数据", raw_query)

    lines = [
        f"地点：{location_label}（纬度 {lat:.2f}, 经度 {lon:.2f}）",
        f"观测时间：{cur.get('time', '未知')}（时区：{forecast.get('timezone', 'auto')}）",
        (
            f"当前天气：{_wmo_desc(cur.get('weather_code'))}，"
            f"气温 {cur.get('temperature_2m', '?')}°C"
            f"（体感 {cur.get('apparent_temperature', '?')}°C），"
            f"湿度 {cur.get('relative_humidity_2m', '?')}%，"
            f"风况 {_wind_dir_desc(cur.get('wind_direction_10m'))} {cur.get('wind_speed_10m', '?')} km/h"
        ),
    ]

    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    rain = daily.get("precipitation_probability_max") or []
    if dates:
        lines.append("未来 3 天预报：")
        for i, day in enumerate(dates[:3]):
            desc = _wmo_desc(codes[i]) if i < len(codes) else "未知"
            lo = tmin[i] if i < len(tmin) else "?"
            hi = tmax[i] if i < len(tmax) else "?"
            rp = f"，降水概率 {rain[i]}%" if i < len(rain) and rain[i] is not None else ""
            lines.append(f"- {day}：{desc}，{lo}°C ~ {hi}°C{rp}")

    lines.append("数据来源：Open-Meteo")
    return "\n".join(lines)


def _query_wttr(city: str, *, timeout: float, raw_query: str) -> str | None:
    """备源 wttr.in JSON API（Open-Meteo 不可达或地名未命中时兜底）。"""
    _emit_progress(2, 3, f"切换备用天气源查询：{city}", raw_query)
    url = _WTTR_URL_TEMPLATE.format(city=urllib.parse.quote(city))
    data = _http_get_json(url, timeout=timeout)
    current_list = data.get("current_condition") or []
    if not current_list:
        return None
    cur = current_list[0]
    area_list = data.get("nearest_area") or []
    area_name = city
    if area_list and isinstance(area_list[0], dict):
        a = area_list[0]
        parts = [
            (a.get("areaName") or [{}])[0].get("value", ""),
            (a.get("country") or [{}])[0].get("value", ""),
        ]
        joined = " · ".join(p for p in parts if p)
        if joined:
            area_name = joined

    desc_list = cur.get("lang_zh") or cur.get("weatherDesc") or [{}]
    desc = desc_list[0].get("value", "未知") if desc_list else "未知"
    _emit_progress(3, 3, "整理天气数据", raw_query)

    lines = [
        f"地点：{area_name}",
        f"观测时间：{cur.get('localObsDateTime', '未知')}",
        (
            f"当前天气：{desc}，气温 {cur.get('temp_C', '?')}°C"
            f"（体感 {cur.get('FeelsLikeC', '?')}°C），"
            f"湿度 {cur.get('humidity', '?')}%，"
            f"风速 {cur.get('windspeedKmph', '?')} km/h"
        ),
    ]

    weather_days = data.get("weather") or []
    if weather_days:
        lines.append("未来预报：")
        for day in weather_days[:3]:
            lines.append(
                f"- {day.get('date', '?')}：{day.get('mintempC', '?')}°C ~ {day.get('maxtempC', '?')}°C"
            )
    lines.append("数据来源：wttr.in")
    return "\n".join(lines)


@tool
def slow_lookup(query: str) -> str:
    """联网查询指定城市的实时天气与未来 3 天预报，并通过流式进度推送查询步骤。

    当用户询问任何城市的当前天气、气温、湿度、风力或未来几天天气预报时调用此工具。
    该工具需要联网调用外部天气服务，调用前会触发人工确认（HITL）。

    Args:
        query: 要查询天气的城市名称（支持中文或英文，例如 "北京"、"上海"、"Tokyo"）。
    """
    city = normalize_city_query(query)
    if not city:
        return "未提供有效的城市名称，请给出具体城市（例如“北京”或“上海”）。"

    timeout = _weather_timeout()
    errors: list[str] = []

    try:
        result = _query_open_meteo(city, timeout=timeout, raw_query=query)
        if result is not None:
            return result
        errors.append(f"Open-Meteo 未找到城市「{city}」")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        logger.warning("[weather] Open-Meteo 查询失败 city=%r: %s", city, exc)
        errors.append(f"Open-Meteo 请求失败（{type(exc).__name__}）")

    try:
        fallback = _query_wttr(city, timeout=timeout, raw_query=query)
        if fallback is not None:
            return fallback
        errors.append(f"wttr.in 未找到城市「{city}」")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        logger.warning("[weather] wttr.in 查询失败 city=%r: %s", city, exc)
        errors.append(f"wttr.in 请求失败（{type(exc).__name__}）")

    return (
        f"暂时无法查询「{city}」的实时天气（{'；'.join(errors)}）。"
        "请确认城市名称拼写正确，或检查服务器是否能访问外网天气服务。"
    )


# 给 builder.py 导入用
demo_tools = [slow_lookup]
