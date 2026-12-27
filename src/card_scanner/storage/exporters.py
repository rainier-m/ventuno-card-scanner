from __future__ import annotations

import csv
import io
import json
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Sequence

from card_scanner.models import ScanRecord


def export_archidekt_csv(scans: Sequence[ScanRecord]) -> str:
    """Export MTG scans in Archidekt CSV import format, aggregating identical printings + finish."""
    agg: OrderedDict[tuple[str, str, str, str], int] = OrderedDict()
    for s in scans:
        if s.game_id != "mtg":
            continue
        foil_col = "" if s.finish in ("", "nonfoil") else s.finish
        key = (s.name, s.set_code.lower(), s.collector_number, foil_col)
        agg[key] = agg.get(key, 0) + s.quantity

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Quantity", "Name", "Edition", "Collector Number", "Foil"])
    for (name, edition, col_num, foil_col), qty in agg.items():
        writer.writerow([qty, name, edition, col_num, foil_col])
    return buf.getvalue()


def export_generic_csv(scans: Sequence[ScanRecord]) -> str:
    buf = io.StringIO()
    fieldnames = [
        "id",
        "session_id",
        "game_id",
        "printing_id",
        "name",
        "set_code",
        "set_name",
        "collector_number",
        "finish",
        "quantity",
        "confidence",
        "price_usd",
        "created_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for s in scans:
        writer.writerow(
            {
                "id": s.id,
                "session_id": s.session_id,
                "game_id": s.game_id,
                "printing_id": s.printing_id,
                "name": s.name,
                "set_code": s.set_code,
                "set_name": s.set_name,
                "collector_number": s.collector_number,
                "finish": s.finish,
                "quantity": s.quantity,
                "confidence": round(s.confidence, 4),
                "price_usd": f"{s.price_usd:.2f}" if s.price_usd is not None else "",
                "created_at": s.created_at,
            }
        )
    return buf.getvalue()


def export_json(scans: Sequence[ScanRecord]) -> str:
    return json.dumps([s.model_dump() for s in scans], indent=2)


def export_obsidian_markdown(
    scans: Sequence[ScanRecord],
    session_name: str = "Scanned Collection",
) -> str:
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total_cards = sum(s.quantity for s in scans)
    total_value = sum((s.price_usd or 0.0) * s.quantity for s in scans)
    games = sorted({s.game_id for s in scans})

    lines = [
        "---",
        f'title: "{session_name} — Scanned Cards"',
        f"date: {today}",
        f"total_cards: {total_cards}",
        f"estimated_value_usd: {total_value:.2f}",
        "tags:",
        "  - project/card-scanner",
        "  - collection/export",
    ]
    for g in games:
        lines.append(f"  - tcg/{g}")
    lines.extend(
        [
            "---",
            "",
            f"# {session_name}",
            "",
            f"- **Total Cards:** {total_cards}",
            f"- **Estimated Value:** ${total_value:.2f} USD",
            f"- **Exported:** {today}",
            "",
            "| Qty | Game | Card Name | Set | # | Finish | Est. USD |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | ---: |",
        ]
    )
    for s in scans:
        price_str = f"${s.price_usd:.2f}" if s.price_usd is not None else "—"
        safe_name = s.name.replace("|", "\\|")
        lines.append(
            f"| {s.quantity} | `{s.game_id}` | {safe_name} | {s.set_code.upper()} | {s.collector_number} | {s.finish} | {price_str} |"
        )
    lines.append("")
    return "\n".join(lines)
