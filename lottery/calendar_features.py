"""Chinese/Gregorian calendar features for experimental research only.

Dates are interpreted as China-local civil dates as recorded in the draw archive.
No calendar feature is assumed to predict a fair independent lottery draw.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache


@lru_cache(maxsize=10000)
def extract_calendar_features(date_text: str) -> dict[str, str]:
    try:
        parts = date_text[:10].split("-")
        if len(parts) != 3:
            raise ValueError
        year, month, day = (int(x) for x in parts)
        solar_date = date(year, month, day)
    except (TypeError, ValueError):
        raise ValueError(f"开奖日期不是有效的 YYYY-MM-DD 日期: {date_text!r}")

    # Imported lazily so the core lottery app can still report a clear
    # dependency error rather than failing during unrelated imports.
    try:
        from lunar_python import Solar
    except ImportError as exc:
        raise RuntimeError(
            "缺少农历历法依赖 lunar-python；请安装 requirements.txt"
        ) from exc

    lunar = Solar.fromYmd(year, month, day).getLunar()
    # lunar-python encodes leap months as negative month numbers.
    raw_lunar_month = int(lunar.getMonth())
    is_leap_month = raw_lunar_month < 0
    lunar_month = abs(raw_lunar_month)
    lunar_day = int(lunar.getDay())
    day_ganzhi = str(lunar.getDayInGanZhi())
    year_ganzhi = str(lunar.getYearInGanZhi())
    month_ganzhi = str(lunar.getMonthInGanZhi())
    zodiac = str(lunar.getYearShengXiao())
    solar_term = str(lunar.getJieQi() or "无节气")
    # Heavenly stems map to the traditional five elements.
    stem = day_ganzhi[0] if day_ganzhi else ""
    element_map = {
        "甲": "木", "乙": "木", "丙": "火", "丁": "火",
        "戊": "土", "己": "土", "庚": "金", "辛": "金",
        "壬": "水", "癸": "水",
    }
    return {
        "weekday": str(solar_date.weekday()),
        "gregorian_month": str(month),
        "gregorian_day_bucket": str((day - 1) // 10),
        "lunar_month": str(lunar_month),
        "lunar_day": str(lunar_day),
        "lunar_day_bucket": str((lunar_day - 1) // 10),
        "lunar_leap_month": str(int(is_leap_month)),
        "year_ganzhi": year_ganzhi,
        "month_ganzhi": month_ganzhi,
        "day_ganzhi": day_ganzhi,
        "year_zodiac": zodiac,
        "day_element": element_map.get(stem, "未知"),
        "solar_term": solar_term,
        "is_solar_term": str(int(solar_term != "无节气")),
    }


FEATURE_KEYS = (
    "weekday",
    "gregorian_month",
    "gregorian_day_bucket",
    "lunar_month",
    "lunar_day_bucket",
    "lunar_leap_month",
    "year_ganzhi",
    "month_ganzhi",
    "day_ganzhi",
    "year_zodiac",
    "day_element",
    "solar_term",
    "is_solar_term",
)
