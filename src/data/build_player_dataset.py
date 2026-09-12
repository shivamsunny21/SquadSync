from statsbombpy import sb
import pandas as pd


COMPETITION_ID = 9
SEASON_ID = 281

# Testing ke liye pehle sirf 5 matches
TEST_MATCH_LIMIT = None


def get_matches():

    matches = sb.matches(
        competition_id=COMPETITION_ID,
        season_id=SEASON_ID
    )

    return matches

def calculate_player_minutes(events):

    # Match duration
    match_end = events["minute"].max()

    # Usually 90+, but protect against unusual data
    if match_end < 90:
        match_end = 90

    # Starting XI
    starting_events = events[
        events["type"] == "Starting XI"
    ]

    starters = set()

    for _, event in starting_events.iterrows():

        tactics = event.get("tactics")

        if isinstance(tactics, dict):

            lineup = tactics.get("lineup", [])

            for player_info in lineup:

                player = player_info.get("player", {})

                player_id = player.get("id")

                if player_id is not None:
                    starters.add(player_id)

    # Player -> [start minute, end minute]
    minutes_info = {}

    for player_id in starters:
        minutes_info[player_id] = [0, match_end]

    # Substitutions
    substitutions = events[
        events["type"] == "Substitution"
    ]

    for _, sub in substitutions.iterrows():

        minute = sub["minute"]

        # Player going OFF
        outgoing_id = sub.get("player_id")

        if pd.notna(outgoing_id):

            outgoing_id = int(outgoing_id)

            if outgoing_id in minutes_info:
                minutes_info[outgoing_id][1] = minute

        # Player coming ON
        incoming_id = sub.get(
            "substitution_replacement_id"
        )

        if pd.notna(incoming_id):

            incoming_id = int(incoming_id)

            minutes_info[incoming_id] = [
                minute,
                match_end
            ]

    # Calculate actual minutes
    player_minutes = {}

    for player_id, times in minutes_info.items():

        start = times[0]
        end = times[1]

        player_minutes[player_id] = max(
            0,
            end - start
        )

    return player_minutes


def extract_player_stats(events, match_id):
    player_minutes = calculate_player_minutes(events)

    player_events = events.dropna(
        subset=["player"]
    )

    players = player_events[
        ["player", "player_id", "team"]
    ].drop_duplicates()

    records = []

    for _, row in players.iterrows():

        player = row["player"]
        player_id = row["player_id"]
        player_id = int(player_id)
        team = row["team"]

        p_events = player_events[
            player_events["player_id"] == player_id
        ]

        # -----------------------
        # PASSES
        # -----------------------

        passes = p_events[
            p_events["type"] == "Pass"
        ]

        total_passes = len(passes)

        completed_passes = (
            passes["pass_outcome"]
            .isna()
            .sum()
        )

        # -----------------------
        # SHOTS
        # -----------------------

        shots = p_events[
            p_events["type"] == "Shot"
        ]

        shots_count = len(shots)

        goals = (
            shots["shot_outcome"] == "Goal"
        ).sum()

        xg = (
            shots["shot_statsbomb_xg"]
            .fillna(0)
            .sum()
        )

        # -----------------------
        # OTHER ACTIONS
        # -----------------------

        carries = (
            p_events["type"] == "Carry"
        ).sum()

        pressures = (
            p_events["type"] == "Pressure"
        ).sum()

        duels = (
            p_events["type"] == "Duel"
        ).sum()

        interceptions = (
            p_events["type"] == "Interception"
        ).sum()

        ball_recoveries = (
            p_events["type"] == "Ball Recovery"
        ).sum()

        records.append({

            "match_id": match_id,

            "player_id": player_id,
            "player": player,
            "team": team,

            "minutes": player_minutes.get(player_id, 0),

            "passes": total_passes,
            "completed_passes": completed_passes,

            "shots": shots_count,
            "goals": goals,
            "xg": round(xg, 4),

            "carries": carries,
            "pressures": pressures,
            "duels": duels,
            "interceptions": interceptions,
            "ball_recoveries": ball_recoveries
        })

    return records


def build_dataset():

    print("Loading match list...\n")

    matches = get_matches()

    # Development test
    if TEST_MATCH_LIMIT is not None:
        matches = matches.head(TEST_MATCH_LIMIT)
    

    all_records = []

    total = len(matches)

    for number, (_, match) in enumerate(
        matches.iterrows(),
        start=1
    ):

        match_id = match["match_id"]

        print(
            f"[{number}/{total}] "
            f"{match['home_team']} vs "
            f"{match['away_team']} "
            f"(Match ID: {match_id})"
        )

        try:

            events = sb.events(
                match_id=match_id
            )

            records = extract_player_stats(
                events,
                match_id
            )

            all_records.extend(records)

            print(
                f"    Players processed: "
                f"{len(records)}"
            )

        except Exception as error:

            print(
                f"    ERROR: {error}"
            )

    return pd.DataFrame(all_records)


if __name__ == "__main__":

    print("\n======================================")
    print("   SQUADSYNC PLAYER DATASET BUILDER")
    print("======================================\n")

    dataset = build_dataset()

    print("\n======================================")
    print("            DATASET SUMMARY")
    print("======================================\n")

    print(
        f"Player-match records: {len(dataset)}"
    )

    print(
        f"Unique players: "
        f"{dataset['player_id'].nunique()}"
    )

    print("\nFirst 10 records:\n")

    print(
        dataset.head(10).to_string(
            index=False
        )
    )

    dataset.to_csv(
        "data/processed/player_multi_match.csv",
        index=False
    )

    print(
        "\nSaved to: "
        "data/processed/player_multi_match.csv"
    )
