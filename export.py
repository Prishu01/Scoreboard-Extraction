"""
export.py — Excel (.xlsx) and PDF export for scoreboard extraction results

Supports two data shapes:
  - Bowling  : players[] array with per-frame rolls and cumulative scores
  - Team sport: home/away teams, scores, period, clock

Usage:
    from export import results_to_excel_bytes, results_to_pdf_bytes
    xlsx = results_to_excel_bytes(results, video_name="game")
    pdf  = results_to_pdf_bytes(results, video_name="game")
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_bowling(results: list[dict[str, Any]]) -> bool:
    for r in results:
        sport = (r.get("sport") or "").lower()
        if "bowl" in sport or r.get("players") is not None:
            return True
    return False


def _valid(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in results if r.get("valid")]


def _fmt_ts(seconds: Any) -> str:
    """Convert float seconds → MM:SS string."""
    try:
        s = int(float(seconds))
        return f"{s // 60:02d}:{s % 60:02d}"
    except (TypeError, ValueError):
        return str(seconds)


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def results_to_excel_bytes(
    results: list[dict[str, Any]],
    video_name: str = "scoreboard",
) -> bytes:
    """
    Build an Excel workbook and return its bytes.

    Sheets produced:
      - "Summary"        — one row per valid reading (always)
      - "Bowling Scores" — formatted scorecard per reading (bowling only)
      - "All Readings"   — raw dump including invalid readings
    """
    from openpyxl import Workbook
    from openpyxl.styles import (
        Alignment, Border, Font, PatternFill, Side
    )
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    wb.remove(wb.active)  # remove default blank sheet

    valid_results = _valid(results)
    bowling = _is_bowling(results)

    # ── colour palette ──────────────────────────────────────────────────
    HDR_FILL   = PatternFill("solid", fgColor="1F3864")   # dark navy
    HDR_FONT   = Font(color="FFFFFF", bold=True, name="Calibri", size=11)
    ALT_FILL   = PatternFill("solid", fgColor="DCE6F1")   # light blue
    ACT_FILL   = PatternFill("solid", fgColor="E2EFDA")   # light green (active player)
    ACT_FONT   = Font(bold=True, color="375623", name="Calibri", size=11)
    TOTAL_FONT = Font(bold=True, color="1F3864", name="Calibri", size=12)
    THIN = Side(style="thin", color="AAAAAA")
    BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
    CENTER = Alignment(horizontal="center", vertical="center")
    LEFT   = Alignment(horizontal="left",   vertical="center")

    def _hdr(ws, row, col, value, width=None):
        cell = ws.cell(row=row, column=col, value=value)
        cell.fill = HDR_FILL
        cell.font = HDR_FONT
        cell.alignment = CENTER
        cell.border = BORDER
        if width:
            ws.column_dimensions[get_column_letter(col)].width = width
        return cell

    def _cell(ws, row, col, value, fill=None, font=None, align=None):
        cell = ws.cell(row=row, column=col, value=value)
        cell.border = BORDER
        cell.alignment = align or CENTER
        if fill:
            cell.fill = fill
        if font:
            cell.font = font
        return cell

    # ── Sheet 1: Summary ────────────────────────────────────────────────
    ws_sum = wb.create_sheet("Summary")
    ws_sum.sheet_view.showGridLines = False

    # Title row
    ws_sum.merge_cells("A1:H1")
    title_cell = ws_sum["A1"]
    title_cell.value = f"Scoreboard Extraction — {video_name}"
    title_cell.font = Font(bold=True, size=16, name="Calibri", color="1F3864")
    title_cell.alignment = LEFT
    ws_sum.row_dimensions[1].height = 28

    ws_sum.merge_cells("A2:H2")
    ws_sum["A2"].value = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Total readings: {len(results)}  |  Valid: {len(valid_results)}"
    ws_sum["A2"].font = Font(italic=True, size=10, color="888888", name="Calibri")
    ws_sum["A2"].alignment = LEFT
    ws_sum.row_dimensions[2].height = 16

    if bowling:
        # Bowling summary — latest scores per player
        hdrs = ["Timestamp", "Player", "Frame 1", "Frame 2", "Frame 3", "Frame 4",
                "Frame 5", "Frame 6", "Frame 7", "Frame 8", "Frame 9", "Frame 10", "Total"]
        for ci, h in enumerate(hdrs, 1):
            _hdr(ws_sum, 4, ci, h, width=10 if ci > 2 else 14)

        row = 5
        for r in valid_results:
            players = r.get("players") or []
            for pi, p in enumerate(players):
                fill = ACT_FILL if p.get("is_active") else (ALT_FILL if pi % 2 == 0 else None)
                font = ACT_FONT if p.get("is_active") else None
                _cell(ws_sum, row, 1, _fmt_ts(r.get("timestamp")), fill=fill, font=font)
                _cell(ws_sum, row, 2, p.get("name", "?"), fill=fill, font=font, align=LEFT)
                frames = p.get("frames") or []
                for fi in range(10):
                    if fi < len(frames):
                        f = frames[fi]
                        rolls = " ".join(str(x) for x in (f.get("rolls") or []))
                        cum   = f.get("cumulative")
                        val   = f"{rolls}\n{cum}" if cum is not None else rolls
                        c = _cell(ws_sum, row, fi + 3, val, fill=fill, font=font)
                        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    else:
                        _cell(ws_sum, row, fi + 3, "", fill=fill)
                total_val = p.get("total")
                tc = _cell(ws_sum, row, 13, total_val, fill=fill)
                tc.font = TOTAL_FONT if p.get("is_active") else Font(bold=True, name="Calibri")
                ws_sum.row_dimensions[row].height = 30
                row += 1
            row += 1  # blank row between readings
    else:
        # Team sport summary
        hdrs = ["Timestamp", "Sport", "Home Team", "Home Score",
                "Away Score", "Away Team", "Period", "Clock", "Source"]
        for ci, h in enumerate(hdrs, 1):
            _hdr(ws_sum, 4, ci, h, width=14)

        for ri, r in enumerate(valid_results, 5):
            fill = ALT_FILL if ri % 2 == 0 else None
            _cell(ws_sum, ri, 1, _fmt_ts(r.get("timestamp")), fill=fill)
            _cell(ws_sum, ri, 2, r.get("sport"),       fill=fill, align=LEFT)
            _cell(ws_sum, ri, 3, r.get("home_team"),   fill=fill)
            _cell(ws_sum, ri, 4, r.get("home_score"),  fill=fill, font=Font(bold=True, size=12))
            _cell(ws_sum, ri, 5, r.get("away_score"),  fill=fill, font=Font(bold=True, size=12))
            _cell(ws_sum, ri, 6, r.get("away_team"),   fill=fill)
            _cell(ws_sum, ri, 7, r.get("period"),      fill=fill)
            _cell(ws_sum, ri, 8, r.get("game_clock"),  fill=fill)
            _cell(ws_sum, ri, 9, r.get("source"),      fill=fill)

    # ── Sheet 2: Bowling Scorecard (bowling only) ────────────────────────
    if bowling and valid_results:
        ws_bowl = wb.create_sheet("Bowling Scorecard")
        ws_bowl.sheet_view.showGridLines = False

        ws_bowl.merge_cells("A1:M1")
        ws_bowl["A1"].value = f"Bowling Scorecard — {video_name}"
        ws_bowl["A1"].font = Font(bold=True, size=16, name="Calibri", color="1F3864")
        ws_bowl["A1"].alignment = LEFT
        ws_bowl.row_dimensions[1].height = 28

        current_row = 3
        for r in valid_results:
            players = r.get("players") or []
            if not players:
                continue

            # Reading header
            ws_bowl.merge_cells(f"A{current_row}:M{current_row}")
            ts_cell = ws_bowl.cell(row=current_row, column=1,
                                   value=f"t = {_fmt_ts(r.get('timestamp'))}")
            ts_cell.font = Font(bold=True, size=11, color="1F3864", name="Calibri")
            ts_cell.fill = PatternFill("solid", fgColor="BDD7EE")
            ts_cell.alignment = LEFT
            ws_bowl.row_dimensions[current_row].height = 20
            current_row += 1

            # Frame column headers
            hdrs = ["Player"] + [str(i) for i in range(1, 11)] + ["TTL"]
            for ci, h in enumerate(hdrs, 1):
                c = _hdr(ws_bowl, current_row, ci, h, width=9 if ci > 1 else 12)
            ws_bowl.column_dimensions["A"].width = 12
            current_row += 1

            # Player rows
            for pi, p in enumerate(players):
                is_active = p.get("is_active", False)
                fill = ACT_FILL if is_active else (ALT_FILL if pi % 2 == 0 else None)
                font = ACT_FONT if is_active else None

                _cell(ws_bowl, current_row, 1, p.get("name", "?"),
                      fill=fill, font=font, align=LEFT)

                frames = p.get("frames") or []
                for fi in range(10):
                    if fi < len(frames):
                        f = frames[fi]
                        rolls = " ".join(str(x) for x in (f.get("rolls") or []))
                        cum   = f.get("cumulative")
                        val   = f"{rolls}\n{cum}" if cum is not None else rolls
                        c = _cell(ws_bowl, current_row, fi + 2, val, fill=fill, font=font)
                        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    else:
                        _cell(ws_bowl, current_row, fi + 2, "", fill=fill)

                total_val = p.get("total")
                tc = _cell(ws_bowl, current_row, 12, total_val, fill=fill)
                tc.font = Font(bold=True, size=13, name="Calibri",
                               color="375623" if is_active else "1F3864")
                ws_bowl.row_dimensions[current_row].height = 30
                current_row += 1

            current_row += 2  # gap between readings

    # ── Sheet 3: All Readings (raw) ──────────────────────────────────────
    ws_raw = wb.create_sheet("All Readings")
    ws_raw.sheet_view.showGridLines = False
    raw_hdrs = ["Timestamp", "Valid", "Source", "Sport",
                "Home Team", "Away Team", "Home Score", "Away Score",
                "Period", "Clock", "Players JSON"]
    for ci, h in enumerate(raw_hdrs, 1):
        _hdr(ws_raw, 1, ci, h, width=16)

    for ri, r in enumerate(results, 2):
        import json as _json
        fill = ALT_FILL if ri % 2 == 0 else None
        players_str = _json.dumps(r.get("players"), ensure_ascii=False) if r.get("players") else ""
        for ci, val in enumerate([
            _fmt_ts(r.get("timestamp")),
            "✓" if r.get("valid") else "✗",
            r.get("source"),
            r.get("sport"),
            r.get("home_team"),
            r.get("away_team"),
            r.get("home_score"),
            r.get("away_score"),
            r.get("period"),
            r.get("game_clock"),
            players_str,
        ], 1):
            c = _cell(ws_raw, ri, ci, val, fill=fill)
            if ci == 11:  # players JSON — left align and wrap
                c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
                ws_raw.row_dimensions[ri].height = 40

    ws_raw.column_dimensions[get_column_letter(11)].width = 60

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------

def results_to_pdf_bytes(
    results: list[dict[str, Any]],
    video_name: str = "scoreboard",
) -> bytes:
    """
    Build a PDF report focused on the actual scoreboard data:
    - Who is playing
    - Their scores
    - Who is winning
    - Full frame-by-frame breakdown (bowling)
    """
    from fpdf import FPDF

    valid_results = _valid(results)
    bowling = _is_bowling(results)

    class PDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 6, f"Scoreboard Report - {video_name}", align="L")
            self.cell(0, 6, f"Page {self.page_no()}", align="R")
            self.ln(1)
            self.set_draw_color(200, 200, 200)
            self.line(10, self.get_y(), 287, self.get_y())
            self.ln(3)

        def footer(self):
            self.set_y(-12)
            self.set_font("Helvetica", "I", 7)
            self.set_text_color(180, 180, 180)
            self.cell(0, 6, f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} | Universal Scoreboard Extractor", align="C")

    pdf = PDF(orientation="L", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.set_margins(10, 14, 10)
    pdf.add_page()

    if not valid_results:
        pdf.set_font("Helvetica", "B", 16)
        pdf.set_text_color(180, 60, 60)
        pdf.cell(0, 20, "No valid scoreboard data extracted.", align="C")
        buf = io.BytesIO()
        pdf.output(buf)
        return buf.getvalue()

    sport = (valid_results[0].get("sport") or "Unknown").title()

    # ── Title ─────────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(31, 56, 100)
    pdf.cell(0, 10, sport + " Scoreboard Report", align="C", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Video: {video_name}   |   {len(valid_results)} readings extracted", align="C", ln=True)
    pdf.ln(4)

    if bowling:
        _pdf_bowling_data(pdf, valid_results)
    else:
        _pdf_team_data(pdf, valid_results)

    buf = io.BytesIO()
    pdf.output(buf)
    return buf.getvalue()


def _pdf_bowling_data(pdf, valid_results: list[dict]) -> None:
    """Bowling-specific PDF: winner callout + per-reading scorecards."""
    from fpdf import FPDF

    # ── Collect all players from latest reading ───────────────────────────
    latest = valid_results[-1]
    players = latest.get("players") or []

    if not players:
        pdf.set_font("Helvetica", "I", 12)
        pdf.set_text_color(150, 60, 60)
        pdf.cell(0, 10, "Player data not extracted from this video.", align="C", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 8, "Check that the scoreboard is clearly visible and YOLO confidence is lowered.", align="C", ln=True)
        return

    # ── Winner / leaderboard box ──────────────────────────────────────────
    scored = [(p.get("name","?"), p.get("total") or 0) for p in players if p.get("total") is not None]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Winner banner
    if scored:
        winner_name, winner_score = scored[0]
        pdf.set_fill_color(226, 239, 218)
        pdf.set_draw_color(55, 86, 35)
        pdf.set_line_width(0.8)
        pdf.set_font("Helvetica", "B", 14)
        pdf.set_text_color(55, 86, 35)
        pdf.cell(0, 12, f"  CURRENT LEADER:  {winner_name}  with  {winner_score} pts",
                 border=1, fill=True, align="C", ln=True)
        pdf.ln(3)

    # ── Leaderboard table ─────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(31, 56, 100)
    pdf.cell(0, 8, f"Players & Scores  (at t = {_fmt_ts(latest.get('timestamp'))})", ln=True)

    col_rank = 18
    col_name = 40
    col_score = 30
    col_status = 50

    # Header
    pdf.set_fill_color(31, 56, 100)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 10)
    for txt, w in [("Rank", col_rank), ("Player", col_name), ("Score", col_score), ("Status", col_status)]:
        pdf.cell(w, 8, txt, border=1, fill=True, align="C")
    pdf.ln()

    for rank, (name, score) in enumerate(scored, 1):
        is_leader = rank == 1
        is_active = any(p.get("name") == name and p.get("is_active") for p in players)
        if is_leader:
            pdf.set_fill_color(226, 239, 218)
            pdf.set_text_color(55, 86, 35)
        elif rank % 2 == 0:
            pdf.set_fill_color(220, 230, 241)
            pdf.set_text_color(40, 40, 40)
        else:
            pdf.set_fill_color(255, 255, 255)
            pdf.set_text_color(40, 40, 40)

        pdf.set_font("Helvetica", "B" if is_leader else "", 10)
        status = "ACTIVE (current turn)" if is_active else ("LEADER" if is_leader else "")
        for val, w in [(f"#{rank}", col_rank), (name, col_name), (str(score), col_score), (status, col_status)]:
            pdf.cell(w, 8, val, border=1, fill=True, align="C")
        pdf.ln()

    pdf.ln(6)

    # ── Per-reading scorecards ────────────────────────────────────────────
    COL_PLAYER = 20
    COL_FRAME  = 22
    COL_TOTAL  = 20
    ROW_H      = 11

    for reading_idx, r in enumerate(valid_results):
        players_r = r.get("players") or []
        if not players_r:
            continue

        if pdf.get_y() > 155:
            pdf.add_page()

        # Section header
        pdf.set_fill_color(189, 215, 238)
        pdf.set_text_color(31, 56, 100)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 7, f"  Scorecard at {_fmt_ts(r.get('timestamp'))}  (reading {reading_idx + 1} of {len(valid_results)})",
                 fill=True, border=0, ln=True)
        pdf.ln(1)

        # Column headers
        pdf.set_fill_color(31, 56, 100)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 8)
        pdf.cell(COL_PLAYER, 7, "Player", border=1, fill=True, align="C")
        for fi in range(1, 11):
            pdf.cell(COL_FRAME, 7, str(fi), border=1, fill=True, align="C")
        pdf.cell(COL_TOTAL, 7, "TTL", border=1, fill=True, align="C")
        pdf.ln()

        for pi, p in enumerate(players_r):
            is_active = p.get("is_active", False)
            if is_active:
                pdf.set_fill_color(226, 239, 218)
                pdf.set_text_color(55, 86, 35)
                pdf.set_font("Helvetica", "B", 9)
            else:
                pdf.set_fill_color(220, 230, 241 if pi % 2 == 0 else 255)
                pdf.set_text_color(40, 40, 40)
                pdf.set_font("Helvetica", "", 9)

            pdf.cell(COL_PLAYER, ROW_H, p.get("name", "?"), border=1, fill=True, align="C")
            frames = p.get("frames") or []
            for fi in range(10):
                if fi < len(frames):
                    f = frames[fi]
                    rolls = " ".join(str(x) for x in (f.get("rolls") or []))
                    cum   = f.get("cumulative")
                    txt   = f"{rolls}({cum})" if cum is not None else rolls
                else:
                    txt = ""
                pdf.cell(COL_FRAME, ROW_H, txt[:8], border=1, fill=True, align="C")

            total_val = p.get("total")
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(COL_TOTAL, ROW_H,
                     str(total_val) if total_val is not None else "--",
                     border=1, fill=True, align="C")
            pdf.ln()

        pdf.ln(4)


def _pdf_team_data(pdf, valid_results: list[dict]) -> None:
    """Team sport PDF: current score banner + score history table."""
    latest = valid_results[-1]

    home = latest.get("home_team") or "Home"
    away = latest.get("away_team") or "Away"
    hs   = latest.get("home_score")
    as_  = latest.get("away_score")
    period = latest.get("period") or ""
    clock  = latest.get("game_clock") or ""

    # Score banner
    pdf.set_fill_color(31, 56, 100)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 22)
    banner_w = 267
    col = banner_w // 3
    pdf.cell(col, 18, str(home), border=0, fill=True, align="C")
    pdf.cell(col, 18, f"{hs}  -  {as_}", border=0, fill=True, align="C")
    pdf.cell(col, 18, str(away), border=0, fill=True, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    pdf.set_fill_color(21, 40, 75)
    pdf.cell(banner_w, 7, f"{period}   {clock}", fill=True, align="C", ln=True)
    pdf.ln(6)

    # Winner callout
    if hs is not None and as_ is not None:
        try:
            if int(hs) > int(as_):
                leader = f"{home} is leading  {hs} - {as_}"
            elif int(as_) > int(hs):
                leader = f"{away} is leading  {as_} - {hs}"
            else:
                leader = "Scores are TIED"
            pdf.set_fill_color(226, 239, 218)
            pdf.set_text_color(55, 86, 35)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 10, f"  {leader}", border=1, fill=True, ln=True)
            pdf.ln(4)
        except (TypeError, ValueError):
            pass

    # Score history table
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(31, 56, 100)
    pdf.cell(0, 7, "Score History", ln=True)

    hdrs   = ["Time", "Home Team", "Home", "Away", "Away Team", "Period", "Clock"]
    widths = [22, 45, 22, 22, 45, 22, 25]

    pdf.set_fill_color(31, 56, 100)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 9)
    for h, w in zip(hdrs, widths):
        pdf.cell(w, 8, h, border=1, fill=True, align="C")
    pdf.ln()

    for ri, r in enumerate(valid_results):
        pdf.set_fill_color(220 if ri % 2 == 0 else 255, 230, 241)
        pdf.set_text_color(40, 40, 40)
        pdf.set_font("Helvetica", "", 9)
        for val, w in zip([
            _fmt_ts(r.get("timestamp")),
            str(r.get("home_team") or ""),
            str(r.get("home_score") or ""),
            str(r.get("away_score") or ""),
            str(r.get("away_team") or ""),
            str(r.get("period") or ""),
            str(r.get("game_clock") or ""),
        ], widths):
            pdf.cell(w, 8, val, border=1, fill=True, align="C")
        pdf.ln()
