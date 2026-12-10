from __future__ import annotations

import re
import unicodedata
from itertools import combinations
from typing import Any, Optional

import pandas as pd

from admin.pbp_game_states import _clock_to_seconds_remaining, _normalize_game_id, _safe_str  # type: ignore

SUB_RE = re.compile(r"^SUB:\s*(.*?)\s+FOR\s+(.*?)\s*$", re.IGNORECASE)
SUB_IN_RE = re.compile(r"^SUB\s+in:\s*(.*?)\s*$", re.IGNORECASE)
SUB_OUT_RE = re.compile(r"^SUB\s+out:\s*(.*?)\s*$", re.IGNORECASE)


def period_length_seconds(period: int) -> float:
    return 300.0 if int(period) > 4 else 720.0


def elapsed_seconds(period: int, clock: Any) -> float:
    period_i = int(period or 0)
    remaining = _clock_to_seconds_remaining(clock)
    if remaining is None:
        remaining = period_length_seconds(period_i)
    if period_i <= 0:
        return 0.0
    if period_i <= 4:
        return ((period_i - 1) * 720.0) + max(0.0, 720.0 - float(remaining))
    return (4 * 720.0) + ((period_i - 5) * 300.0) + max(0.0, 300.0 - float(remaining))


def sort_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return events.copy()
    d = events.copy()
    d["_elapsed"] = [elapsed_seconds(period, clock) for period, clock in zip(d["period"], d["clock"])]
    if "event_number" in d.columns:
        d["_event_number"] = pd.to_numeric(d["event_number"], errors="coerce").fillna(0)
    elif "actionNumber" in d.columns:
        d["_event_number"] = pd.to_numeric(d["actionNumber"], errors="coerce").fillna(0)
    else:
        d["_event_number"] = range(len(d))
    ordered = d.sort_values(["_elapsed", "_event_number"], kind="stable").drop(columns=["_elapsed", "_event_number"])
    # Raw action numbers are not chronological when corrections are appended.
    # Keep them for diagnostics; use this ordinal for lineup interval bounds.
    ordered["event_order"] = ordered.groupby("game_id", sort=False).cumcount() if "game_id" in ordered else range(len(ordered))
    return ordered


def _clean_name(value: Any) -> str:
    text = unicodedata.normalize("NFKD", _safe_str(value))
    text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


LINEUP_RECONSTRUCTION_VERSION = "2"

SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
# Historical PBP names, keyed by NBA person ID rather than mutable display name.
HISTORICAL_NAMES = {
    202683: ("Enes Kanter",),
    1627815: ("Sheldon McClellan",),
    2403: ("Nene",),
    1897: ("Ron Artest", "Metta Sandiford-Artest"),
    201965: ("Jeff Pendergraph",),
    # Older feeds use both given-name/family-name orders for these players.
    2397: ("Yao Ming",),
    201146: ("Yi Jianlian",),
    2775: ("Ha Seung-Jin",),
    1627753: ("Qi Zhou",),
    1917: ("Zhizhi Wang",),
    1642905: ("Yang Hansen",),
}
NameCandidates = dict[tuple[int, str], frozenset[int]]
Lineup = frozenset[int]


def _name_aliases(value: Any) -> set[str]:
    cleaned = _clean_name(value)
    parts = cleaned.split()
    if not parts:
        return set()
    aliases = {cleaned}
    # Keep suffixed forms, but generate abbreviated forms from the real surname.
    versions = [parts]
    if parts[-1] in SUFFIXES and len(parts) > 1:
        versions.append(parts[:-1])
    for tokens in versions:
        aliases.add(" ".join(tokens))
        if len(tokens) == 1:
            continue
        for start in range(1, len(tokens)):
            family = " ".join(tokens[start:])
            if family in SUFFIXES:
                continue
            aliases.add(family)
            for length in range(1, len(tokens[0]) + 1):
                aliases.add(f"{tokens[0][:length]} {family}")
    return {variant for name in aliases for variant in (name, name.replace("oe", "o"))}


def _name_candidates(box_players: pd.DataFrame) -> NameCandidates:
    index: dict[tuple[int, str], set[int]] = {}
    for row in box_players.to_dict("records"):
        team_id, player_id = int(row["team_id"]), int(row["player_id"])
        if team_id <= 0 or player_id <= 0:
            continue
        for value in (row.get("player_name"), *HISTORICAL_NAMES.get(player_id, ())):
            for name in _name_aliases(value):
                index.setdefault((team_id, name), set()).add(player_id)
    return {key: frozenset(ids) for key, ids in index.items()}


def _name_index(box_players: pd.DataFrame) -> dict[tuple[int, str], int]:
    """Unique-only view for callers that have no on-court context."""
    return {key: next(iter(ids)) for key, ids in _name_candidates(box_players).items() if len(ids) == 1}


def _lookup_name(team_id: int, value: str, names: dict) -> frozenset[int]:
    cleaned = _clean_name(value)
    # Exact forms take precedence over normalization fallbacks. Never strip an
    # explicit suffix if it distinguishes two players in this game's roster.
    keys = [cleaned, cleaned.replace("oe", "o")]
    for key in keys:
        ids = names.get((int(team_id), key))
        if ids is not None:
            return frozenset([ids]) if isinstance(ids, int) else frozenset(ids)
    parts = cleaned.split()
    if len(parts) > 1 and parts[-1] in SUFFIXES:
        return _lookup_name(team_id, " ".join(parts[:-1]), names)
    return frozenset()


def _sub_names(description: str) -> tuple[Optional[str], Optional[str]]:
    match = SUB_RE.match(description.strip())
    if match:
        return match.group(2), match.group(1)
    match = SUB_OUT_RE.match(description.strip())
    if match:
        return match.group(1), None
    match = SUB_IN_RE.match(description.strip())
    return (None, match.group(1)) if match else (None, None)


def _resolve_sub_in(team_id: int, description: str, names: dict) -> Optional[int]:
    _out, incoming = _sub_names(description)
    ids = _lookup_name(team_id, incoming, names) if incoming is not None else frozenset()
    return next(iter(ids)) if len(ids) == 1 else None


def _resolve_sub_out(team_id: int, description: str, names: dict) -> Optional[int]:
    outgoing, _in = _sub_names(description)
    ids = _lookup_name(team_id, outgoing, names) if outgoing is not None else frozenset()
    return next(iter(ids)) if len(ids) == 1 else None


def _is_sub_in_only(description: str) -> bool:
    return SUB_IN_RE.match(description.strip()) is not None


def _is_sub_out_only(description: str) -> bool:
    return SUB_OUT_RE.match(description.strip()) is not None


def _on_court_actor(event: dict) -> int:
    kind = event["event_type"]
    description = _safe_str(event.get("description")).lower()
    # Bench technicals/ejections are not evidence of playing time.
    if any(word in description for word in ("technical", "t.foul", "bench", "delay of game")):
        return 0
    if kind not in {"2pt", "3pt", "made shot", "missed shot", "freethrow", "free throw",
                    "rebound", "turnover", "foul", "jumpball", "steal", "block"} and not (
                        not kind and re.search(r"\b(steal|block)\b", description)):
        return 0
    return int(event.get("player_id") or 0)


def _sub_candidates(event: dict, names: NameCandidates, pool: set[int]) -> tuple[set[int], set[int]]:
    outgoing, incoming = _sub_names(_safe_str(event.get("description")))
    team_id = int(event["team_id"])
    out_ids = set(_lookup_name(team_id, outgoing, names)) & pool if outgoing is not None else {0}
    in_ids = set(_lookup_name(team_id, incoming, names)) & pool if incoming is not None else {0}
    actor = int(event.get("player_id") or 0)
    # V3 personId identifies the outgoing player on a combined substitution,
    # and the named participant on split rows. Use it to distinguish surnames.
    if outgoing is not None and actor in pool:
        if actor in out_ids or not out_ids:
            out_ids = {actor}
    elif incoming is not None and actor in pool and _is_sub_in_only(event["description"]):
        if actor in in_ids or not in_ids:
            in_ids = {actor}
    return out_ids, in_ids


def _period_states(events: list[dict], box: pd.DataFrame, team_id: int,
                   names: NameCandidates, period: int) -> tuple[list[set[int]], list[str]]:
    """Return identities shared by every feasible path, before and after events.

    Each layer maps a possible on-court set to its predecessors. A backwards
    pass discards paths contradicted by later actions, resolving ambiguous
    substitutions without an arbitrary tie-break or guessed fifth player.
    """
    team_box = box[box["team_id"].eq(team_id)]
    pool = set(int(v) for v in team_box.loc[team_box["minutes"].gt(0), "player_id"])
    # A recorded on-court action outweighs a missing/rounded box minute entry.
    roster = set(int(v) for v in team_box["player_id"])
    pool |= {_on_court_actor(e) for e in events if int(e["team_id"]) == team_id} & roster
    pool.discard(0)
    for event in events:
        if int(event["team_id"]) == team_id and event["event_type"] == "substitution":
            outgoing, incoming = _sub_candidates(event, names, roster)
            # An explicit entry/exit is participation evidence even when a
            # last-second appearance rounds to 0:00 in the box score.
            for ids in (outgoing, incoming):
                if len(ids) == 1:
                    pool.update(ids - {0})
    if len(pool) < 5:
        return [set() for _ in range(len(events) + 1)], ["insufficient_players"] * (len(events) + 1)

    starters = frozenset(int(v) for v in team_box.loc[team_box["starter_flag"].astype(bool), "player_id"])
    anchor = starters if period == 1 and len(starters) == 5 and starters <= pool else None

    failure = "inconsistent_period"

    def solve(initial: set[Lineup]) -> Optional[list[set[Lineup]]]:
        nonlocal failure
        layers: list[dict[Lineup, set[Lineup]]] = [{state: set() for state in initial}]
        previous_clock = None
        departed: set[int] = set()
        for event in events:
            elapsed = elapsed_seconds(period, event["clock"])
            own = int(event["team_id"]) == team_id
            substitution = own and event["event_type"] == "substitution"
            if elapsed != previous_clock:
                departed.clear()
            actor = _on_court_actor(event) if own else 0
            if actor not in roster:
                actor = 0  # Team turnovers/rebounds use the team ID as personId.
            outgoing, incoming = _sub_candidates(event, names, pool) if substitution else (set(), set())
            edges: dict[Lineup, set[Lineup]] = {}
            for state in layers[-1]:
                if previous_clock is not None and elapsed != previous_clock and len(state) != 5:
                    continue
                if actor and not substitution and actor not in state and actor not in departed:
                    continue
                if substitution:
                    for player_out in outgoing:
                        if player_out and player_out not in state:
                            continue
                        for player_in in incoming:
                            if player_in and player_in in state:
                                continue
                            after = (state - {player_out}) | ({player_in} if player_in else set())
                            edges.setdefault(frozenset(after), set()).add(state)
                else:
                    edges.setdefault(state, set()).add(state)
            if not edges:
                failure = f"inconsistent_period:event={event['event_number']}:{event.get('description', '')}"
                return None
            layers.append(edges)
            if substitution:
                # Late/corrected actions are sometimes numbered after the same-
                # clock substitution. A uniquely identified outgoing participant
                # was demonstrably on court earlier at this exact timestamp.
                if len(outgoing) == 1:
                    departed.update(outgoing - {0})
                departed.difference_update(incoming)
            previous_clock = elapsed
        viable = {state for state in layers[-1] if len(state) == 5}
        if not viable:
            return None
        paths: list[set[Lineup]] = [set() for _ in layers]
        paths[-1] = viable
        for i in range(len(layers) - 1, 0, -1):
            paths[i-1] = set().union(*(layers[i][state] for state in paths[i]))
        return paths

    paths = solve({anchor}) if anchor else None
    if paths is None:
        paths = solve({frozenset(combo) for combo in combinations(sorted(pool), 5)})
    if paths is None:
        return [set() for _ in range(len(events) + 1)], [failure] * (len(events) + 1)
    states = [set.intersection(*(set(state) for state in layer)) for layer in paths]
    reasons = ["" if len(layer) == 1 else "ambiguous_period" for layer in paths]
    return states, reasons


def reconstruct_game_lineups(
    events: pd.DataFrame, box_players: pd.DataFrame, *, game_id: str, season: str,
    home_team_id: int, away_team_id: int,
) -> pd.DataFrame:
    columns = ["game_id", "season", "segment_id", "period", "start_elapsed", "end_elapsed",
               "start_event_order", "end_event_order", "home_team_id", "away_team_id",
               "home_players", "away_players", "valid_lineup", "error"]
    game_id_norm = _normalize_game_id(game_id)
    if events.empty:
        return pd.DataFrame(columns=columns)
    game_events = sort_events(events[events["game_id"].map(_normalize_game_id).eq(game_id_norm)])
    box = box_players[box_players["game_id"].map(_normalize_game_id).eq(game_id_norm)].copy()
    names = _name_candidates(box)
    rows: list[dict] = []
    for period, period_frame in game_events.groupby("period", sort=False):
        period = int(period)
        if period <= 0:
            continue
        records = period_frame.to_dict("records")
        home, home_errors = _period_states(records, box, home_team_id, names, period)
        away, away_errors = _period_states(records, box, away_team_id, names, period)
        period_start = sum(period_length_seconds(p) for p in range(1, period))
        start = period_start
        start_event = int(records[0]["event_order"])
        state_index = 0

        def append(end: float, end_event: int) -> None:
            # Keep zero-clock intervals when events occurred between transitions;
            # they are needed to attribute same-clock shots and free throws.
            if end < start or (end == start and end_event <= start_event):
                return
            h, a = home[state_index], away[state_index]
            error = "; ".join(f"{team}:{reason}" for team, reason in (
                (home_team_id, home_errors[state_index]), (away_team_id, away_errors[state_index])) if reason)
            rows.append(dict(game_id=game_id_norm, season=season, segment_id=len(rows), period=period,
                start_elapsed=float(start), end_elapsed=float(end), start_event_order=start_event,
                end_event_order=end_event, home_team_id=int(home_team_id), away_team_id=int(away_team_id),
                home_players=sorted(h), away_players=sorted(a),
                valid_lineup=len(h) == len(a) == 5 and not error and not (h & a), error=error))

        for i, event in enumerate(records):
            if (home[i+1], away[i+1], home_errors[i+1], away_errors[i+1]) == (home[state_index], away[state_index], home_errors[state_index], away_errors[state_index]):
                continue
            at = elapsed_seconds(period, event["clock"])
            number = int(event["event_order"])
            append(at, number)
            start, start_event, state_index = at, number, i+1
        period_end = period_start + period_length_seconds(period)
        append(period_end, int(records[-1]["event_order"]) + 1)
    return pd.DataFrame(rows, columns=columns)
