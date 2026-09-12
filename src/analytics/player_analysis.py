from statsbombpy import sb
import pandas as pd


MATCH_ID = 3895302


def load_events(match_id):
    return sb.events(match_id=match_id)


def get_player_stats(events):

    # Events without a player (Half Start etc.) remove
    player_events = events.dropna(subset=["player"])

    players = player_events[
        ["player", "team"]
    ].drop_duplicates()

    player_stats = []

    for _, row in players.iterrows():

        player = row["player"]
        team = row["team"]

        events_p = player_events[
            (player_events["player"] == player) &
            (player_events["team"] == team)
        ]

        # -----------------------
        # PASSES
        # -----------------------

        passes = events_p[
            events_p["type"] == "Pass"
        ]

        total_passes = len(passes)

        completed_passes = (
            passes["pass_outcome"].isna().sum()
        )

        if total_passes > 0:
            pass_accuracy = (
                completed_passes / total_passes
            ) * 100
        else:
            pass_accuracy = 0

        # -----------------------
        # SHOTS
        # -----------------------

        shots = events_p[
            events_p["type"] == "Shot"
        ]

        total_shots = len(shots)

        goals = (
            shots["shot_outcome"] == "Goal"
        ).sum()

        xg = shots[
            "shot_statsbomb_xg"
        ].fillna(0).sum()

        # -----------------------
        # OTHER ACTIONS
        # -----------------------

        carries = (
            events_p["type"] == "Carry"
        ).sum()

        pressures = (
            events_p["type"] == "Pressure"
        ).sum()

        tackles = (
            events_p["type"] == "Duel"
        ).sum()

        interceptions = (
            events_p["type"] == "Interception"
        ).sum()

        player_stats.append({

            "Player": player,
            "Team": team,

            "Passes": total_passes,
            "Completed Passes": completed_passes,
            "Pass Accuracy %": round(pass_accuracy, 2),

            "Shots": total_shots,
            "Goals": goals,
            "xG": round(xg, 2),

            "Carries": carries,
            "Pressures": pressures,
            "Duels": tackles,
            "Interceptions": interceptions
        })

    return pd.DataFrame(player_stats)


if __name__ == "__main__":

    print("\n========================================")
    print("       SQUADSYNC PLAYER ANALYSIS")
    print("========================================\n")

    print(f"Loading match: {MATCH_ID}\n")

    events = load_events(MATCH_ID)

    stats = get_player_stats(events)

    # Sort players by number of passes
    stats = stats.sort_values(
        by="Passes",
        ascending=False
    )

    print(stats.to_string(index=False))

    # Save results for future modules
    stats.to_csv(
        "data/processed/player_match_stats.csv",
        index=False
    )

    print(
        "\nPlayer statistics saved to "
        "data/processed/player_match_stats.csv"
    )