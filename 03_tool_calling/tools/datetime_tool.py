"""Current datetime tool using IANA timezone names."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from schemas import DateTimeArgs, ToolResult


def get_current_datetime(args: DateTimeArgs) -> ToolResult:
    """Return the current time for a valid IANA timezone."""
    try:
        timezone = ZoneInfo(args.timezone)
    except ZoneInfoNotFoundError:
        return ToolResult(ok=False, tool="get_current_datetime", error="invalid IANA timezone")

    now = datetime.now(timezone)
    return ToolResult(
        ok=True,
        tool="get_current_datetime",
        data={
            "timezone": args.timezone,
            "iso_datetime": now.isoformat(timespec="seconds"),
        },
    )
