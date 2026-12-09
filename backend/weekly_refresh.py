"""
Weekly maintenance for the Render cron (also runnable by hand).

Keeps MongoDB fresh so the web app stays fast and its numbers current:
  - NHL: rebuild the CURRENT season (rich per-game stats) → upsert games +
    schedule, then log results (season accuracy on /status).
  - MLB: rebuild the CURRENT season → upsert schedule, log results.
  - NFL: rebuild the CURRENT season (scores only, one call per week) → upsert
    games + schedule, log results.
  - NBA: rebuild the CURRENT season (scores only, one call per game-date) →
    upsert games + schedule, log results.

The models are Elo (see elo.py) — a cheap one-pass rating rebuild with no
training — so nothing here trains or caches a model. (The MLB starting-pitcher
collection was dropped when the model went to a clean team-only Elo; it returns
here if/when a starting-pitcher Elo adjustment is added.)

Historical team-game data is immutable and assumed already in MongoDB from the
initial full scrape (`nhl_scraper.py` / `mlb_scraper.py`). This script only
touches the current season.

Run:  python weekly_refresh.py
"""

import os


def refresh_nhl() -> None:
    print("\n=== NHL: current season → MongoDB ===")
    import sports.nhl.scraper as S
    from sports.nhl.database import get_game_keys, upsert_games, upsert_schedule
    from seasons import current_season

    label = current_season("nhl")

    # Schedule + results are cheap (one API call per team, no play-by-play), so
    # rebuild them in full every run — that keeps upcoming games and any
    # corrected scores current.
    sched = S.build_schedule_df(label)
    if sched.empty:
        print("  (no current-season games available yet)")
        return
    print(f"  schedule: {upsert_schedule(sched):,} upserted")

    # Rich per-game stats are expensive (~2 API calls per game), and a played
    # game never changes — so only reconstruct games MongoDB doesn't have yet.
    fresh = S.new_completed_games(label, get_game_keys())
    if fresh.empty:
        print("  games:    already up to date")
    else:
        print(f"  games:    {upsert_games(fresh):,} upserted")

    # current-season skater box + starting goalies (injury/availability adjustment)
    try:
        S.refresh_player_box([label])
    except Exception as e:
        print(f"  ⚠ player-box refresh failed: {e}")

    # recompute the small per-player value template the web app reads at predict time
    try:
        from sports.nhl.lineup import refresh_value_table
        print(f"  values:   {refresh_value_table():,} player values stored")
    except Exception as e:
        print(f"  ⚠ value-table refresh failed: {e}")

    S.generate_results(sched)
    from sports.nhl.database import set_refresh_time
    set_refresh_time()


def refresh_mlb() -> None:
    print("\n=== MLB: current season → MongoDB ===")
    import sports.mlb.scraper as S
    from sports.mlb.database import upsert_schedule

    cur = S.scrape_current_season()
    if not cur.empty:
        print(f"  schedule: {upsert_schedule(cur):,} upserted")

        # current-season batting box scores (dormant hitter signal)
        try:
            S.refresh_player_box([S.CURRENT_SEASON])
        except Exception as e:
            print(f"  ⚠ player-box refresh failed: {e}")

        # current-season starting-pitcher starts (the active pitcher-quality signal)
        try:
            n = S.refresh_pitcher_starts([S.CURRENT_SEASON])
            print(f"  pitchers: {len(n):,} starter lines stored")
        except Exception as e:
            print(f"  ⚠ pitcher-starts refresh failed: {e}")

        # recompute the small per-player value template the web app reads
        try:
            from sports.mlb.lineup import refresh_value_table
            print(f"  values:   {refresh_value_table():,} player values stored")
        except Exception as e:
            print(f"  ⚠ value-table refresh failed: {e}")

        S.generate_results(cur)
        from sports.mlb.database import set_refresh_time
        set_refresh_time()


def refresh_nfl() -> None:
    print("\n=== NFL: current season → MongoDB ===")
    import sports.nfl.scraper as S
    from sports.nfl.database import upsert_games, upsert_schedule

    cur = S.build_current_season()
    if cur.empty:
        print("  (no current-season games available yet)")
        return
    print(f"  schedule: {upsert_schedule(cur):,} upserted")
    done = cur[cur["Rslt"].notna()]
    if not done.empty:
        print(f"  games:    {upsert_games(done):,} upserted")

    # starting QBs for the current season (lineup-aware predictor) — one summary
    # call per completed game, current season only; past seasons are immutable.
    try:
        S.refresh_qb_starts([S.CURRENT_SEASON])
    except Exception as e:
        print(f"  ⚠ QB starts refresh failed: {e}")

    # current-season player box for the general (non-QB) injury adjustment
    try:
        S.refresh_player_box([S.CURRENT_SEASON])
    except Exception as e:
        print(f"  ⚠ player-box refresh failed: {e}")

    # recompute the small per-player (skill) value template the web app reads
    try:
        from sports.nfl.lineup import refresh_value_table
        print(f"  values:   {refresh_value_table():,} player values stored")
    except Exception as e:
        print(f"  ⚠ value-table refresh failed: {e}")

    S.generate_results(cur)
    from sports.nfl.database import set_refresh_time
    set_refresh_time()


def refresh_nba() -> None:
    print("\n=== NBA: current season → MongoDB ===")
    import sports.nba.scraper as S
    from sports.nba.database import upsert_games, upsert_schedule

    cur = S.build_current_season()
    if cur.empty:
        print("  (no current-season games available yet)")
        return
    print(f"  schedule: {upsert_schedule(cur):,} upserted")
    done = cur[cur["Rslt"].notna()]
    if not done.empty:
        print(f"  games:    {upsert_games(done):,} upserted")

    # per-player box scores for the current season (injury/availability
    # adjustment) — one summary call per completed game; past seasons immutable.
    try:
        S.refresh_player_box([S.CURRENT_SEASON])
    except Exception as e:
        print(f"  ⚠ player-box refresh failed: {e}")

    # recompute the small per-player value template the web app reads
    try:
        from sports.nba.lineup import refresh_value_table
        print(f"  values:   {refresh_value_table():,} player values stored")
    except Exception as e:
        print(f"  ⚠ value-table refresh failed: {e}")

    S.generate_results(cur)
    from sports.nba.database import set_refresh_time
    set_refresh_time()


if __name__ == "__main__":
    if not os.getenv("MONGODB_URI"):
        print("MONGODB_URI not set — nothing to refresh.")
    else:
        refresh_nhl()
        refresh_mlb()
        refresh_nfl()
        refresh_nba()
        print("\n=== Weekly refresh done ===")
